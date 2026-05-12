"""
3D Joint Water-Fat Separation and Deblurring for dual-echo Cones MRI
===========================================================================

Fieldmap is pre-computed. This code performs both the deblurring due
to fat off-resonance and spatially-varying deblurring due to
fieldmap-induced phase.


Forward model:
    Dual-echo blurred images from deblurred water (m_w) and (m_f) images:
    g_n(r) = SVC_n[R_n · m_w](r)
           + IFFT[ Kf_n(k) · FFT[ SVC_n[R_n · CF_n · m_f] ] ](r)
            
    where:
        R_n   : image-space multiply by exp(i2π · TE_n · df0(r))
                fieldmap-induced phase offset at each echo
        SVC_n   : Σ_b  Mask_b · IFFT · MTF_b · FFT
                (MTF_b = exp(i2π · df_bin_b · t(k)), one term per B0 bin)
                spatially-varying convolution, the fieldmap is binned.
        CF_n = Σ_m w_m · exp(i2π · TE_n · δf_m)
                the fat Dixon phase-offset 
        Kf_n(k) = Σ_m w_m · exp(i2π · δf_m · t(k))
                inludes the fat phase accumulation along the readout.
        
"""

import numpy as np
import sigpy as sp
from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt


def _select_backend(device_id: int):
    """
    Select NumPy (CPU) or CuPy (GPU) as the array backend.

    Parameters
    ----------
    device_id : int
        Device index. ``-1`` selects CPU; non-negative values select the
        corresponding CUDA device.

    Returns
    -------
    backend : module
        ``numpy`` or ``cupy``.
    is_gpu : bool
        True when running on GPU.
    ctx : context manager
        ``cupy.cuda.Device`` or ``_NullCtx`` for CPU.
    """
    if device_id == -1:
        return np, False, _NullCtx()
    try:
        import cupy as cp
        device = cp.cuda.Device(device_id)
        device.use()
        return cp, True, device
    except Exception as exc:
        import warnings
        warnings.warn(f"GPU unavailable ({exc}); falling back to CPU.")
        return np, False, _NullCtx()


class _NullCtx:
    """No-op context manager used as a CPU stand-in for ``cupy.cuda.Device``."""
    def __enter__(self):  return self
    def __exit__(self, *_): pass


def _make_phasor_fieldmap_linop(volume_shape, echo_time, field_map, backend):
    """
    Build the fieldmap phase linop in image-space 
    R_n: x(r) → exp(i2π · TE_n · df0(r)) · x(r).

    Parameters
    ----------
    volume_shape : tuple of int
        3-D volume shape (Nx, Ny, Nz).
    echo_time : float
        Echo time in seconds.
    field_map : float32 array, shape volume_shape
        B0 field map in Hz.
    backend : module
        Array backend (``numpy`` or ``cupy``).

    Returns
    -------
    sigpy.linop.Multiply
        Point-wise multiplication linop of shape volume_shape → volume_shape.
    """
    phase = backend.float32(2.0 * np.pi * echo_time) * field_map
    kernel = backend.exp(phase * backend.complex64(1j))
    return sp.linop.Multiply(volume_shape, kernel)


def _make_bin_op(volume_shape, bin_weights, bin_frequency, time_map, backend):
    """
    Build one frequency-bin term of the spatially-varying convolution S_n.

    Computes Diag(bin_weights) · IFFT · Diag(MTF_b) · FFT using soft
    linear-interpolation spatial weights instead of hard bin masks.

    Parameters
    ----------
    volume_shape : tuple of int
        3-D volume shape (Nx, Ny, Nz).
    bin_weights : float32 array, shape volume_shape
        Soft bin weights in [0, 1].
    bin_frequency : float
        Bin center frequency in Hz.
    time_map : float32 array, shape volume_shape
        Readout time t(k) at each k-space voxel, in seconds.
    backend : module
        Array backend (``numpy`` or ``cupy``).

    Returns
    -------
    sigpy.linop.Linop
        Linop of shape volume_shape → volume_shape.
    """
    phase = 2.0 * np.pi * bin_frequency * time_map
    mtf = backend.exp(1j * phase).astype(backend.complex64)

    fft = sp.linop.FFT(volume_shape)
    ifft = sp.linop.IFFT(volume_shape)
    weight_op = sp.linop.Multiply(volume_shape, bin_weights.astype(backend.complex64))

    return weight_op * ifft * sp.linop.Multiply(volume_shape, mtf) * fft


def _build_svc_linop(volume_shape, kernel_info, echo_index, backend):
    """
    Build S_n = Σ_b Mask_b · IFFT · Diag(MTF_b) · FFT (spatially-varying convolution operator).

    Accumulates per-bin ops with soft linear-interpolation weights.

    Parameters
    ----------
    volume_shape : tuple of int
        3-D volume shape (Nx, Ny, Nz).
    kernel_info : dict
        Kernel table produced by ``_build_kernel_table``.
    echo_index : int
        Echo index into ``kernel_info["echo_times"]``.
    backend : module
        Array backend (``numpy`` or ``cupy``).

    Returns
    -------
    sigpy.linop.Linop
        Linop of shape volume_shape → volume_shape.
    """
    lower_bin     = kernel_info["lower_bin"]
    bin_fraction  = kernel_info["bin_fraction"]
    min_bin_index = kernel_info["min_bin_index"]
    num_bins      = kernel_info["num_bins"]
    bin_width     = kernel_info["bin_width"]
    time_map      = kernel_info["time_map"]

    S_n = None
    zero = backend.float32(0.0)
    for bin_index in range(num_bins):
        weights = backend.where(lower_bin == bin_index,     1.0 - bin_fraction, zero) \
                + backend.where(lower_bin == bin_index - 1, bin_fraction,        zero)
        weights = weights.astype(backend.float32)

        if not backend.any(weights > 0):
            continue

        bin_frequency = float((bin_index + min_bin_index) * bin_width)
        bin_op = _make_bin_op(volume_shape, weights, bin_frequency, time_map, backend)
        S_n = bin_op if S_n is None else S_n + bin_op

    if S_n is None:
        S_n = sp.linop.Identity(volume_shape)

    return S_n


def _build_fat_phase_linop(volume_shape, echo_time, fat_frequencies, fat_weights, backend):
    """
    Build CF_n = Σ_m w_m · exp(i2π · δf_m · TE_n) as a scalar multiply linop.

    Parameters
    ----------
    volume_shape : tuple of int
        3-D volume shape (Nx, Ny, Nz).
    echo_time : float
        Absolute echo time in seconds.
    fat_frequencies : float32 1-D array
        Fat resonance offsets in Hz.
    fat_weights : float32 1-D array
        Spectral weights (should sum to 1).
    backend : module
        Array backend (``numpy`` or ``cupy``).

    Returns
    -------
    sigpy.linop.Multiply
        Scalar-valued multiply linop of shape volume_shape → volume_shape.
    """
    fat_phase_scalar = backend.zeros((), dtype=backend.complex64)
    for component_index in range(len(fat_frequencies)):
        phase = backend.float32(2.0 * np.pi * float(fat_frequencies[component_index]) * echo_time)
        fat_phase_scalar = (
            fat_phase_scalar
            + fat_weights[component_index].astype(backend.complex64)
            * backend.exp(phase * backend.complex64(1j))
        )
    return sp.linop.Multiply(
        volume_shape, fat_phase_scalar * backend.ones(volume_shape, dtype=backend.complex64)
    )


def _make_channel_linops(volume_shape, backend):
    """
    Return linops that extract or insert a single channel from a two-channel volume.

    Parameters
    ----------
    volume_shape : tuple of int
        3-D volume shape (Nx, Ny, Nz).
    backend : module
        Array backend (``numpy`` or ``cupy``).

    Returns
    -------
    SelectW : sigpy.linop.Linop
        Extracts channel 0 (water) — shape (Nx, Ny, Nz, 2) → (Nx, Ny, Nz).
    SelectF : sigpy.linop.Linop
        Extracts channel 1 (fat) — shape (Nx, Ny, Nz, 2) → (Nx, Ny, Nz).
    """
    class _Select(sp.linop.Linop):
        def __init__(self, channel):
            self.channel = channel
            super().__init__(volume_shape, (*volume_shape, 2))

        def _apply(self, input_array):
            return input_array[..., self.channel].copy()

        def _adjoint_linop(self):
            return _Insert(self.channel)

    class _Insert(sp.linop.Linop):
        def __init__(self, channel):
            self.channel = channel
            super().__init__((*volume_shape, 2), volume_shape)
            self._buffer = backend.zeros((*volume_shape, 2), dtype=backend.complex64)

        def _apply(self, input_array):
            self._buffer[...] = backend.complex64(0.0)
            self._buffer[..., self.channel] = input_array
            return self._buffer

        def _adjoint_linop(self):
            return _Select(self.channel)

    return _Select(0), _Select(1)


def _build_B_linop(volume_shape, num_echoes, kernel_info, fat_frequencies, fat_weights, backend):
    """
    Build the full forward operator B : (Nx, Ny, Nz, 2) → (Nx, Ny, Nz, num_echoes).

    Each echo's sub-operator is built on the fly and discarded after use so
    that only one echo's kernel volumes are live in GPU memory at a time.

    For echo n:
        water branch : S_n · R_n · Select_w
        fat branch   : IFFT · Diag(Kf_n) · FFT · S_n · R_n · CF_n · Select_f

        Kf_n(k) = Σ_m w_m · exp(i2π · δf_m · t(k))

    Parameters
    ----------
    volume_shape : tuple of int
        3-D volume shape (Nx, Ny, Nz).
    num_echoes : int
        Number of echoes.
    kernel_info : dict
        Kernel table produced by ``_build_kernel_table``.
    fat_frequencies : float32 1-D array
        Fat resonance offsets in Hz.
    fat_weights : float32 1-D array
        Spectral weights (should sum to 1).
    backend : module
        Array backend (``numpy`` or ``cupy``).

    Returns
    -------
    sigpy.linop.Linop
        Linop of shape (Nx, Ny, Nz, 2) → (Nx, Ny, Nz, num_echoes).
    """
    time_map = kernel_info["time_map"]
    fft  = sp.linop.FFT(volume_shape)  # , axes=(0, 1)
    ifft = sp.linop.IFFT(volume_shape)

    def _build_echo_op(echo_index):
        """Build the (Nx, Ny, Nz, 2) → (Nx, Ny, Nz) linop for one echo."""
        SelectW, SelectF = _make_channel_linops(volume_shape, backend)

        S_n = _build_svc_linop(volume_shape, kernel_info, echo_index, backend)
        relative_echo_time = float(
            kernel_info["echo_times"][echo_index] - kernel_info["echo_times"][0]
        )
        R_n = _make_phasor_fieldmap_linop(volume_shape, relative_echo_time, kernel_info["field_map"], backend)

        absolute_echo_time = float(kernel_info["echo_times"][echo_index])
        CF_n = _build_fat_phase_linop(
            volume_shape, absolute_echo_time, fat_frequencies, fat_weights, backend
        )

        fat_readout_kernel = backend.zeros(volume_shape, dtype=backend.complex64)
        for component_index in range(len(fat_frequencies)):
            phase = - 2.0 * np.pi * fat_frequencies[component_index] * time_map
            fat_readout_kernel += (
                fat_weights[component_index].astype(backend.complex64)
                * backend.exp(1j * phase)
            )
        Kf_n = sp.linop.Multiply(volume_shape, fat_readout_kernel)

        water_op = S_n * R_n * SelectW
        fat_op   = ifft * Kf_n * fft * S_n * R_n * CF_n * SelectF
        return water_op + fat_op

    class _BLinop(sp.linop.Linop):
        def __init__(self):
            super().__init__((*volume_shape, num_echoes), (*volume_shape, 2))

        def _apply(self, input_array):
            out = backend.zeros((*volume_shape, num_echoes), dtype=backend.complex64)
            for echo_index in range(num_echoes):
                echo_op = _build_echo_op(echo_index)
                out[..., echo_index] = echo_op * input_array
            return out

        def _adjoint_linop(self):
            return _BHLinop()

    class _BHLinop(sp.linop.Linop):
        def __init__(self):
            super().__init__((*volume_shape, 2), (*volume_shape, num_echoes))

        def _apply(self, input_array):
            out = backend.zeros((*volume_shape, 2), dtype=backend.complex64)
            for echo_index in range(num_echoes):
                echo_op = _build_echo_op(echo_index)
                out += echo_op.H * input_array[..., echo_index]
            return out

        def _adjoint_linop(self):
            return _BLinop()

    return _BLinop()


def _build_kernel_table(time_map, echo_times, field_map, bin_width, backend):
    """
    Build the soft-bin kernel table used by the SVC linops.

    Each voxel is assigned a lower bin index ``lower_bin`` and a fractional
    offset ``bin_fraction`` so bin ``lower_bin`` carries weight
    ``1 - bin_fraction`` and bin ``lower_bin + 1`` carries weight
    ``bin_fraction`` (linear interpolation between adjacent bins).

    Parameters
    ----------
    time_map : float32 array, shape (Nx, Ny, Nz)
        Readout time t(k) at each k-space voxel, in seconds.
    echo_times : array, shape (N_te,)
        Echo times in seconds.
    field_map : float32 array, shape (Nx, Ny, Nz)
        B0 field map in Hz.
    bin_width : float
        Frequency bin width in Hz.
    backend : module
        Array backend (``numpy`` or ``cupy``).

    Returns
    -------
    kernel_info : dict
        Contains ``lower_bin``, ``bin_fraction``, ``min_bin_index``,
        ``num_bins``, ``bin_width``, ``time_map``, ``field_map``,
        ``echo_times``.
    min_bin_index : int
        Index of the lowest frequency bin.
    """
    fmin = float(field_map.min())
    fmax = float(field_map.max())

    min_bin_index = int(np.floor(fmin / bin_width))
    max_bin_index = int(np.ceil(fmax  / bin_width))
    num_bins = (max_bin_index - min_bin_index) + 1

    bin_coord    = field_map / backend.float32(bin_width) - backend.float32(min_bin_index)
    lower_bin    = backend.floor(bin_coord).astype(backend.int32)
    bin_fraction = (bin_coord - lower_bin).astype(backend.float32)

    lower_bin    = backend.clip(lower_bin, 0, num_bins - 1)
    bin_fraction = backend.where(lower_bin >= num_bins - 1, backend.float32(0.0), bin_fraction)

    kernel_info = dict(
        lower_bin     = lower_bin,
        bin_fraction  = bin_fraction,
        min_bin_index = min_bin_index,
        num_bins      = num_bins,
        bin_width     = bin_width,
        time_map      = time_map,
        field_map     = field_map,
        echo_times    = echo_times,
    )
    return kernel_info, min_bin_index


class WFDeblur3D:
    """
    3D joint water-fat separation and deblurring via conjugate gradient.

    Parameters
    ----------
    blurred_imgs : complex ndarray, shape (Nx, Ny, Nz, N_echoes)
    field_map    : float ndarray,   shape (Nx, Ny, Nz)  — B0 field map in Hz
    time_map     : float ndarray,   shape (Nx, Ny, Nz)  — t(k) in seconds
    params : dict
        Required:  "TE_s", "fat_freqs", "fat_weights"
        Optional:  "freq_inc" (default 5.0 Hz), "max_iter" (20),
                   "tol" (0.0), "verbose" (True), "device" (0)
    """

    def __init__(self, blurred_imgs, field_map, time_map, params):
        self.params = params
        device_id = int(params.get("device", 0))
        self.backend, self.using_gpu, self._dev_ctx = _select_backend(device_id)
        backend = self.backend

        self.blurred_imgs = backend.asarray(np.asarray(blurred_imgs, dtype=np.complex64))
        self.field_map    = backend.asarray(np.asarray(field_map,    dtype=np.float32))
        self.time_map     = backend.asarray(np.asarray(time_map,     dtype=np.float32))

        assert self.blurred_imgs.ndim == 4, "blurred_imgs must be (Nx, Ny, Nz, N_te)"
        Nx, Ny, Nz, num_echoes = self.blurred_imgs.shape
        assert self.field_map.shape == (Nx, Ny, Nz), "field_map shape mismatch"
        assert self.time_map.shape  == (Nx, Ny, Nz), "time_map shape mismatch"

        self.echo_times      = backend.asarray(np.asarray(params["TE_s"],      dtype=np.float32))
        self.fat_frequencies = backend.asarray(np.asarray(params["fat_freqs"], dtype=np.float32))

        fat_weights = np.asarray(params["fat_weights"], dtype=np.float32)
        weight_sum = float(fat_weights.sum())
        if abs(weight_sum - 1.0) > 1e-4:
            import warnings
            warnings.warn(
                f"fat_weights sum to {weight_sum:.6f}, not 1.0 — normalising automatically."
            )
            fat_weights = fat_weights / weight_sum
        self.fat_weights = backend.asarray(fat_weights)

        assert len(self.echo_times) == num_echoes, "len(TE_s) must equal blurred_imgs.shape[-1]"
        # assert num_echoes >= 2, "Need at least 2 echoes"

        self.bin_width = float(params.get("freq_inc", 5.0))
        self.max_iter  = int(  params.get("max_iter", 20))
        self.tol       = float(params.get("tol",      0.0))
        self.verbose   = bool( params.get("verbose",  True))
        self.debug   = bool( params.get("debug",  False))

        self._water = None
        self._fat   = None

    @property
    def water(self):
        """Deblurred water image. Available after ``run()``."""
        if self._water is None:
            raise RuntimeError("Call run() first.")
        return self._water

    @property
    def fat(self):
        """Deblurred fat image. Available after ``run()``."""
        if self._fat is None:
            raise RuntimeError("Call run() first.")
        return self._fat

    def run(self):
        """
        Run conjugate-gradient water-fat deblurring.

        Builds the forward operator, solves the linear least-squares problem,
        and stores results in :attr:`water` and :attr:`fat`.
        """
        backend = self.backend
        Nx, Ny, Nz, num_echoes = self.blurred_imgs.shape

        if self.verbose:
            print("Building kernel info...")
        kernel_info, _ = _build_kernel_table(
            self.time_map, self.echo_times, self.field_map, self.bin_width, backend,
        )
        if self.verbose:
            print(f"  {kernel_info['num_bins']} frequency bins at {self.bin_width} Hz/bin")

        if self.verbose:
            print("Building linop...")
        B = _build_B_linop(
            (Nx, Ny, Nz), num_echoes, kernel_info,
            self.fat_frequencies, self.fat_weights, backend,
        )

        x0_param = self.params.get("x0", None)
        if x0_param is not None:
            x0 = backend.asarray(np.asarray(x0_param, dtype=np.complex64))
        else:
            x0 = backend.zeros((Nx, Ny, Nz, 2), dtype=backend.complex64)

        if self.verbose:
            print("Running CG...")

        if self.debug:
            self.y0 = B * x0

        app = sp.app.LinearLeastSquares(
            B,
            self.blurred_imgs,
            x=x0,
            max_iter=self.max_iter,
            tol=self.tol,
            solver='ConjugateGradient',
            show_pbar=self.verbose,
            save_objective_values=True,
        )
        f = app.run()

        if self.debug:
            self.y_last = B * f

            plt.figure()
            plt.plot(app.objective_values)
            plt.xlabel('iteration')
            plt.ylabel('objective')
            plt.grid(True)
            plt.show()
        print(f"start={app.objective_values[0]:.3e}  end={app.objective_values[-1]:.3e}")

        if self.using_gpu:
            import cupy as cp
            self._water = cp.asnumpy(f[..., 0])
            self._fat   = cp.asnumpy(f[..., 1])
        else:
            self._water = np.asarray(f[..., 0])
            self._fat   = np.asarray(f[..., 1])

        if self.verbose:
            print("Done.")


def make_time_map(traj, dwell_time, image_shape, first_occurrence=True):
    """
    Build a 3D readout-time map from a Cones k-space trajectory.

    Maps each occupied k-space voxel to the time at which it was sampled.
    Unsampled voxels are left at zero; fill gaps afterward with
    ``interpolate_time_map``.

    Parameters
    ----------
    traj : float array, shape (3, n_timepoints, n_cones)
        k-space trajectory in voxel units.
    dwell_time : float
        Dwell time per readout sample in seconds.
    image_shape : tuple of int
        3-D image grid shape (nx, ny, nz).
    first_occurrence : bool, optional
        When True, each gridded k-space location records only the first sample that
        lands there; when False the last write wins. Default is True.

    Returns
    -------
    time_map : float32 array, shape (nx, ny, nz)
        Readout time in seconds at each k-space voxel.
    """
    print(f'traj shape {traj.shape}')

    nx, ny, nz = image_shape
    n_timepoints, n_cones = traj.shape[1], traj.shape[2]
    readout_times = np.arange(n_timepoints, dtype=np.float32) * dwell_time

    traj -= np.min(traj, axis=(1, 2), keepdims=True)
    coords = np.round(traj).astype(np.int32)
    kx_idx = coords[0].T.ravel()
    ky_idx = coords[1].T.ravel()
    kz_idx = coords[2].T.ravel()
    in_bounds = (
        (kx_idx >= 0) & (kx_idx < nx) &
        (ky_idx >= 0) & (ky_idx < ny) &
        (kz_idx >= 0) & (kz_idx < nz)
    )
    readout_times_flat = np.broadcast_to(readout_times[:, None], (n_timepoints, n_cones)).T.ravel()
    kx_valid    = kx_idx[in_bounds]
    ky_valid    = ky_idx[in_bounds]
    kz_valid    = kz_idx[in_bounds]
    times_valid = readout_times_flat[in_bounds]

    time_map = np.zeros((nx, ny, nz), dtype=np.float32)

    if first_occurrence:
        linear_idx = np.ravel_multi_index((kx_valid, ky_valid, kz_valid), (nx, ny, nz))
        _, first_occurrences = np.unique(linear_idx, return_index=True)
        time_map[kx_valid[first_occurrences],
                 ky_valid[first_occurrences],
                 kz_valid[first_occurrences]] = times_valid[first_occurrences]
    else:
        time_map[kx_valid, ky_valid, kz_valid] = times_valid

    return time_map


def interpolate_time_map(time_map):
    """
    Fill unsampled k-space voxels by nearest-neighbor distance transform.

    DC plane voxels (kx=nx//2, ky=ny//2, kz=nz//2) are treated as
    unsampled regardless of stored value to avoid DC-offset artifacts.

    Parameters
    ----------
    time_map : float32 array, shape (nx, ny, nz)
        Sparse readout-time map with zeros at unsampled locations.

    Returns
    -------
    time_map_interp : float32 array, shape (nx, ny, nz)
        Dense readout-time map with all voxels filled.
    """
    nx, ny, nz = time_map.shape
    time_map_interp = time_map.copy()

    sampled_mask = time_map_interp > 0
    sampled_mask[nx//2, :, :] = False
    sampled_mask[:, ny//2, :] = False
    sampled_mask[:, :, nz//2] = False

    nearest = distance_transform_edt(
        ~sampled_mask, return_distances=False, return_indices=True)
    time_map_interp[~sampled_mask] = time_map_interp[tuple(nearest[:, ~sampled_mask])]

    return time_map_interp
