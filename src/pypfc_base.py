# Copyright (C) 2026 Håkan Hallberg
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE file for full license text

import numpy as np
import itertools
import datetime
import torch
import time
from fractions import Fraction
from scipy.spatial import cKDTree
from scipy.ndimage import zoom
from skimage import measure
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch.nn.functional as F
from typing import Union, Tuple, Optional, Dict, Any, List
from pypfc_grid import setup_grid

class setup_base(setup_grid):

    def __init__(self, domain_size: np.ndarray, ndiv: np.ndarray, config: Dict[str, Any]) -> None:
        """
        Initialize the base PFC setup with domain parameters and device configuration.
        
        Parameters
        ----------
        domain_size : ndarray of float, shape (3,)
            Physical size of the simulation domain [Lx, Ly, Lz] in lattice parameter units.
        ndiv : ndarray of int, shape (3,)
            Number of grid divisions [nx, ny, nz]. Must be even numbers for FFT compatibility.
        config : dict
            Configuration parameters as key-value pairs.
            See the [pyPFC overview](core.md) for a complete list of the configuration parameters.
            
        Raises
        ------
        ValueError
            If dtype_gpu is not torch.float32 or torch.float64.
        ValueError
            If GPU is requested but no GPU is available.
        """

        # Initiate the inherited grid class
        # =================================
        super().__init__(domain_size, ndiv)

        # Set the data types
        self._struct                  = config['struct']
        self._alat                    = config['alat']
        self._sigma                   = config['sigma']
        self._npeaks                  = config['npeaks']
        self._alpha                   = np.array(config['alpha'], dtype=config['dtype_cpu'])
        self._dtype_cpu               = config['dtype_cpu']
        self._dtype_gpu               = config['dtype_gpu']
        self._device_number           = config['device_number']
        self._device_type             = config['device_type']
        self._set_num_threads         = config['torch_threads']
        self._set_num_interop_threads = config['torch_threads_interop']
        self._verbose                 = config['verbose']
        self._density_interp_order    = config['density_interp_order']
        self._density_threshold       = config['density_threshold']
        self._density_merge_distance  = config['density_merge_distance']
        self._pf_iso_level            = config['pf_iso_level']

        # Set complex GPU array precision based on dtype_gpu
        # ==================================================
        if self._dtype_gpu == torch.float32:
            self._ctype_gpu = torch.cfloat
        elif self._dtype_gpu == torch.float64:
            self._ctype_gpu = torch.cdouble
        else:
            raise ValueError("dtype_gpu must be torch.float32 or torch.float64")

        # Set computing environment (CPU/GPU)
        # ===================================
        nGPU = torch.cuda.device_count()
        if nGPU>0 and self._device_type.upper() == 'GPU':
            self._device = torch.device('cuda')
            torch.cuda.set_device(self._device_number)
            # Additional info when using GPU
            if self._verbose:
                for gpuNr in range(nGPU):
                    print(f'GPU {gpuNr}: {torch.cuda.get_device_name(gpuNr)}')
                    print(f'       Compute capability:    {torch.cuda.get_device_properties(gpuNr).major}.{torch.cuda.get_device_properties(gpuNr).minor}')
                    print(f'       Total memory:          {round(torch.cuda.get_device_properties(gpuNr).total_memory/1024**3,2)} GB')
                    print(f'       Allocated memory:      {round(torch.cuda.memory_allocated(gpuNr)/1024**3,2)} GB')
                    print(f'       Cached memory:         {round(torch.cuda.memory_reserved(gpuNr)/1024**3,2)} GB')
                    print(f'       Multi processor count: {torch.cuda.get_device_properties(gpuNr).multi_processor_count}')
                    print(f'')
                print(f'Current GPU: {torch.cuda.current_device()}')
            torch.cuda.empty_cache() # Clear GPU cache
        elif nGPU==0 and self._device_type.upper() == 'GPU':
            raise ValueError(f'No GPU available, but GPU requested: device_number={self._device_number}')
        elif self._device_type.upper() == 'CPU':
            self._device = torch.device('cpu') 
            torch.set_num_threads(self._set_num_threads)
            if torch.get_num_interop_threads() != self._set_num_interop_threads:
                torch.set_num_interop_threads(self._set_num_interop_threads)
            if self._verbose:
                print(f"Using {self._set_num_threads} CPU threads and {self._set_num_interop_threads} interop threads.")
        if self._verbose:
            print(f'Using device: {self._device}')

        # Get wave vector operator
        # ========================
        if self._verbose: tstart = time.time()
        self._k2_d = self.evaluate_k2_d()
        if self._verbose:
            tend = time.time()
            print(f'Time to evaluate k2_d: {tend-tstart:.3f} s')

# =====================================================================================

    def set_verbose(self, verbose: bool) -> None:
        """
        Set verbose output mode for debugging and monitoring.
        
        Parameters
        ----------
        verbose : bool
            If True, enables detailed timing and progress output.
        """
        self._verbose = verbose

# =====================================================================================

    def get_verbose(self) -> bool:
        """
        Get the current verbose output setting.
        
        Returns
        -------
        bool
            Current verbose mode setting.
        """
        return self._verbose

# =====================================================================================

    def set_dtype_cpu(self, dtype: type) -> None:
        """
        Set the CPU data type for numpy arrays.
        
        Parameters
        ----------
        dtype : numpy.dtype
            NumPy data type for CPU computations (e.g., np.float32, np.float64).
        """
        self._dtype_cpu = dtype

# =====================================================================================

    def get_dtype_cpu(self) -> type:
        """
        Get the current CPU data type.
        
        Returns
        -------
        numpy.dtype
            Current NumPy data type used for CPU arrays.
        """
        return self._dtype_cpu

# =====================================================================================

    def set_dtype_gpu(self, dtype: torch.dtype) -> None:
        """
        Set the GPU data type for PyTorch tensors.
        
        Parameters
        ----------
        dtype : torch.dtype
            PyTorch data type for GPU computations (e.g., torch.float32, torch.float64).
        """
        self._dtype_gpu = dtype

# =====================================================================================

    def get_dtype_gpu(self) -> torch.dtype:
        """
        Get the current GPU data type.
        
        Returns
        -------
        torch.dtype
            Current PyTorch data type used for GPU tensors.
        """
        return self._dtype_gpu

# =====================================================================================
#     
    def set_device_type(self, device_type: str) -> None:
        """
        Set the computation device type.
        
        Parameters
        ----------
        device_type : str
            Device type for computations. Options: 'CPU', 'GPU'.
        """
        self._device_type = device_type

# =====================================================================================

    def get_device_type(self) -> str:
        """
        Get the current computation device type.
        
        Returns
        -------
        str
            Current device type ('CPU' or 'GPU').
        """
        return self._device_type

# =====================================================================================

    def set_device_number(self, device_number: int) -> None:
        """
        Set the GPU device number for multi-GPU systems.
        
        Parameters
        ----------
        device_number : int
            GPU device index (0, 1, 2, ...) for CUDA computations.
        """
        self._device_number = device_number

# =====================================================================================

    def get_device_number(self) -> int:
        """
        Get the current GPU device number.
        
        Returns
        -------
        int
            Current GPU device index.
        """
        return self._device_number

# =====================================================================================

    def set_k2_d(self, k2_d: torch.Tensor) -> None:
        """
        Set the wave vector magnitude squared tensor.
        
        Parameters
        ----------
        k2_d : torch.Tensor
            Wave vector magnitude squared (k²) tensor in Fourier space.
            Used for FFT-based operations and differential operators.
        """
        self._k2_d = k2_d

# =====================================================================================

    def get_k2_d(self) -> torch.Tensor:
        """
        Get the wave vector magnitude squared tensor.
        
        Returns
        -------
        torch.Tensor
            Wave vector magnitude squared (k²) tensor in Fourier space.
        """
        return self._k2_d

# =====================================================================================

    def get_torch_threads(self) -> Tuple[int, int]:
        """
        Get the current PyTorch thread configuration.
        
        Returns
        -------
        tuple of int
            (num_threads, num_interop_threads) for PyTorch operations.
        """
        return torch.get_num_threads(), torch.get_num_interop_threads()

# =====================================================================================
#     
    def set_torch_threads(self, nthreads: int, nthreads_interop: int) -> None:
        """
        Set PyTorch thread configuration for CPU operations.
        
        Parameters
        ----------
        nthreads : int
            Number of threads for intra-op parallelism.
        nthreads_interop : int
            Number of threads for inter-op parallelism.
        """
        torch.set_num_threads(nthreads)
        torch.set_num_interop_threads(nthreads_interop)
        self._set_num_threads         = nthreads
        self._set_num_interop_threads = nthreads_interop

# =====================================================================================

    def set_alpha(self, alpha: Union[List[float], np.ndarray]) -> None:
        """
        Set the Gaussian peak widths for the two-point correlation function.
        
        Parameters
        ----------
        alpha : array_like of float
            Gaussian peak widths (α_i) for each peak in the correlation function.
        """
        self._alpha = alpha

# =====================================================================================

    def get_alpha(self) -> np.ndarray:
        """
        Get the Gaussian peak widths for the two-point correlation function.
        
        Returns
        -------
        alpha : ndarray of float
            Gaussian peak widths (α_i) for each peak in the correlation function.
        """
        return self._alpha

# =====================================================================================

    def get_time_stamp(self) -> str:
        """
        Get current timestamp string.
        
        Returns
        -------
        timestamp : str
            Current date and time in format: YYYY-MM-DD HH:MM.
        """
        return datetime.datetime.now().strftime('%Y-%m-%d %H:%M')

# =====================================================================================

    def get_k(self, npoints: int, dspacing: float) -> np.ndarray:
        """
        Define a 1D wave vector for Fourier space operations.

        Parameters
        ----------
        npoints : int
            Number of grid points. Must be even.
        dspacing : float
            Grid spacing in real space.

        Returns
        -------
        k : ndarray of float
            1D wave vector array with proper frequency ordering for FFTs.
            
        Raises
        ------
        ValueError
            If npoints is not an even number.
        """

        # Check input
        if np.mod(npoints,2) != 0:
            raise ValueError(f"The number of grid points must be an even number, got npoints={npoints}")

        delk = 2*np.pi / (npoints*dspacing)
        k    = np.zeros(npoints, dtype=self._dtype_cpu)

        k[:npoints//2] = np.arange(0, npoints//2) * delk
        k[npoints//2:] = np.arange(-npoints//2, 0) * delk

        return k
    
    # =====================================================================================

    def evaluate_k2_d(self) -> torch.Tensor:
        """
        Evaluate the sum of squared wave vectors for FFT operations.
        
        Computes $k^2 = k_x^2 + k_y^2 + k_z^2$ on the computational device
        using PyTorch FFT frequency grids. This is fundamental for Fourier-space
        operations in PFC simulations.
        
        Returns
        -------
        k2_d : torch.Tensor, shape (nx, ny, nz_half)
            Sum of squared wave vectors on the device. The z-dimension is 
            reduced due to real FFT symmetry (nz_half = nz//2 + 1).
        """

        kx    = 2 * torch.pi * torch.fft.fftfreq(self._nx, d=self._dx, device=self._device, dtype=self._dtype_gpu)
        ky    = 2 * torch.pi * torch.fft.fftfreq(self._ny, d=self._dy, device=self._device, dtype=self._dtype_gpu)
        kz    = 2 * torch.pi * torch.fft.fftfreq(self._nz, d=self._dz, device=self._device, dtype=self._dtype_gpu)
        k2_d  = torch.zeros((self._nx, self._ny, self._nz_half), dtype=self._dtype_gpu, device=self._device)
        k2_d += kx[:, None, None] ** 2
        k2_d += ky[None, :, None] ** 2
        k2_d += kz[None, None, :self._nz_half] ** 2
        
        return k2_d.contiguous()
    
    # =====================================================================================

    def get_integrated_field_in_volume(self, field: np.ndarray, limits: Union[List[float], np.ndarray]) -> float:
        """
        Integrate a field variable within a defined volume.
        
        Performs numerical integration of a field variable over a specified
        3D volume on a Cartesian grid.

        Parameters
        ----------
        field : ndarray of float, shape (nx, ny, nz)
            Field to be integrated over the specified volume.
        limits : array_like of float, length 6
            Spatial integration limits: [xmin, xmax, ymin, ymax, zmin, zmax].

        Returns
        -------
        result : float
            Result of the volume integration.
        """

        # Grid
        nx,ny,nz = self._ndiv
        dx,dy,dz = self._ddiv

        # Integration limits
        xmin,xmax,ymin,ymax,zmin,zmax = limits

        # Create a grid of coordinates
        x = np.linspace(0, (nx-1) * dx, nx)
        y = np.linspace(0, (ny-1) * dy, ny)
        z = np.linspace(0, (nz-1) * dz, nz)
        
        # Create a meshgrid of coordinates
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

        # Create a boolean mask for the integration limits
        mask = ((X >= xmin) & (X <= xmax) &
                (Y >= ymin) & (Y <= ymax) &
                (Z >= zmin) & (Z <= zmax))

        # Perform integration using the mask
        result = np.sum(field[mask]) * dx * dy * dz

        return result
      
# =====================================================================================

    def get_field_average_along_axis(self, field: np.ndarray, axis: int) -> np.ndarray:
        """
        Evaluate the mean value of a field variable along a specified axis.
        
        Computes the spatial average of a 3D field along one axis, 
        reducing the dimensionality by averaging over the other two axes.

        Parameters
        ----------
        field : ndarray of float, shape (nx, ny, nz)
            3D field variable to be averaged.
        axis : str
            Axis to average along: x, y or z (case insensitive).

        Returns
        -------
        result : ndarray of float
            1D array containing mean values along the specified axis.
            Shape depends on the axis: (nx,), (ny,), or (nz,).
            
        Raises
        ------
        ValueError
            If axis is not x, y or z.
        """

        # Evaluate the mean field value along the specified axis
        # ======================================================
        if axis.upper() == 'X':
            result = np.mean(field, axis=(1,2))
        elif axis.upper() == 'Y':
            result = np.mean(field, axis=(0,2))
        elif axis.upper() == 'Z':
            result = np.mean(field, axis=(0,1))
        else:
            raise ValueError("Axis must be 'x', 'y', or 'z'.")

        return result
      
# =====================================================================================

    def get_integrated_field_along_axis(self, field: np.ndarray, axis: int) -> np.ndarray:
        """
        Integrate a field variable along a specified axis.
        
        Performs numerical integration of a 3D field variable along one axis,
        integrating over the two orthogonal directions.

        Parameters
        ----------
        field : ndarray of float, shape (nx, ny, nz)
            3D field variable to be integrated.
        axis : str
            Axis to integrate along: x, y or z (case insensitive).

        Returns
        -------
        result : ndarray of float
            1D array containing integrated values along the specified axis.
            Shape depends on the axis: (nx,), (ny,), or (nz,).
            
        Raises
        ------
        ValueError
            If axis is not x, y or z.
        """

        # Grid
        # ====
        dx,dy,dz = self._ddiv

        # Integrate along the specified axis
        # ==================================
        if axis.upper() == 'X':
            # Integrate over y and z for each x
            result = np.sum(field, axis=(1,2)) * dy * dz
        elif axis.upper() == 'Y':
            # Integrate over x and z for each y
            result = np.sum(field, axis=(0,2)) * dx * dz
        elif axis.upper() == 'Z':
            # Integrate over x and y for each z
            result = np.sum(field, axis=(0,1)) * dx * dy
        else:
            raise ValueError("Axis must be 'x', 'y', or 'z'.")

        return result
      
# =====================================================================================

    def interpolate_atoms(self, intrp_pos: np.ndarray, pos: np.ndarray, values: np.ndarray, num_nnb: int = 8, power: int = 2) -> np.ndarray:
        """
        Interpolate values at given positions using inverse distance weighting.
        
        Performs 3D interpolation in a periodic domain using inverse distance
        weighting: interpolated_value = Σ(wi × vi) / Σ(wi), where wi = 1 / (di^power).
        
        Parameters
        ----------
        intrp_pos : ndarray of float, shape (n_intrp, 3)
            3D coordinates of positions where values should be interpolated.
        pos : ndarray of float, shape (n_particles, 3)
            3D coordinates of particles with known values.
        values : ndarray of float, shape (n_particles,)
            Values at the particle positions to be interpolated.
        num_nnb : int, optional
            Number of nearest neighbors to use for interpolation.
        power : float, optional
            Power for inverse distance weighting.
            
        Returns
        -------
        interp_val : ndarray of float, shape (n_intrp,)
            Interpolated values at the specified positions.
        """

        n_interp   = intrp_pos.shape[0]
        interp_val = np.zeros(n_interp, dtype=self._dtype_cpu)

        # Generate periodic images of the source positions
        images = np.vstack([pos + np.array([dx, dy, dz]) * self._domain_size
                            for dx in (-1, 0, 1)
                            for dy in (-1, 0, 1)
                            for dz in (-1, 0, 1)])
        
        # Replicate values for all periodic images
        values_periodic = np.tile(values, 27)  # 3^3 = 27 periodic images
        
        # Create KDTree for efficient neighbor search
        tree = cKDTree(images)
        
        # Parameters for inverse distance weighting
        k_neighbors = min(num_nnb, len(pos))  # Number of nearest neighbors to use
        epsilon     = 1e-12  # Small value to avoid division by zero
        
        # Vectorized neighbor search for all interpolation points at once
        distances, indices = tree.query(intrp_pos, k=k_neighbors)
        
        # Handle exact matches (distance < epsilon)
        exact_matches = distances[:, 0] < epsilon
        
        # Initialize output array
        interp_val = np.zeros(n_interp, dtype=self._dtype_cpu)
        
        # For exact matches, use the nearest neighbor value directly
        if np.any(exact_matches):
            interp_val[exact_matches] = values_periodic[indices[exact_matches, 0]]
        
        # For non-exact matches, use inverse distance weighting
        non_exact = ~exact_matches
        if np.any(non_exact):
            # Get distances and indices for non-exact matches
            dist_subset = distances[non_exact]
            idx_subset = indices[non_exact]
            
            # Compute weights: 1 / distance^power
            weights = 1.0 / (dist_subset ** power)
            
            # Get values for all neighbors
            neighbor_values = values_periodic[idx_subset]
            
            # Compute weighted sum and total weights
            weighted_sum = np.sum(weights * neighbor_values, axis=1)
            total_weight = np.sum(weights, axis=1)
            
            # Store interpolated values
            interp_val[non_exact] = weighted_sum / total_weight

        return interp_val

# =====================================================================================

    def interpolate_density_maxima(self, den: Union[np.ndarray, torch.Tensor], ene: Optional[Union[np.ndarray, torch.Tensor]] = None, fields: Optional[Union[np.ndarray, torch.Tensor]] = None) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Find density field maxima and interpolate atomic positions and properties.
        
        Identifies local maxima in the density field as atomic positions and performs
        high-order interpolation to obtain sub-grid precision coordinates. Also 
        interpolates associated field values at the atomic positions.
        
        Parameters
        ----------
        den : ndarray of float, shape (nx,ny,nz)
            Density field from PFC simulation.
        ene : ndarray of float, shape (nx,ny,nz), optional
            Energy field for interpolation at atomic positions.
        fields : list of ndarray, optional
            List of additional fields for interpolation at atomic positions.
            Each array should have shape (nx,ny,nz).
            
        Returns
        -------
        atom_coord : ndarray of float, shape (n_maxima,3)
            Interpolated coordinates of density maxima (atomic positions).
        atom_data : ndarray of float, shape (n_maxima, 2+n_phase_fields)
            Interpolated field values at atomic positions.
            Columns: [density, energy, field1, field2, ..., fieldN]
            
        Notes
        -----
        Local maxima are found with a non-strict comparison within a neighborhood of
        half-width `_density_interp_order` grid points, so that peaks centered between
        grid points are not missed. Maxima below `_density_threshold` times the maximum
        density are discarded. Positions are refined to sub-grid precision by parabolic
        interpolation along each axis, and maxima closer than `_density_merge_distance`
        are merged, accounting for periodicity of the domain. Field values are obtained
        at the refined positions by local tri-quadratic (27-point) interpolation.
        On a CUDA device, the maxima are detected on the GPU (with fallback to the CPU
        if the GPU runs out of memory). Input fields may be numpy arrays or torch tensors.

        Weak density maxima (e.g. partially occupied sites at grain boundaries) are
        counted as atoms unless `_density_threshold` is raised to exclude them.
        """

        if self._verbose: tstart = time.time()

        ddiv   = np.asarray(self._ddiv, dtype=float)
        dsize  = np.asarray(self._domain_size, dtype=float)
        shape  = np.array(den.shape)
        radius = int(self._density_interp_order)

        # Local maxima above the density threshold. A point is a maximum if it is not lower than any point
        # in the surrounding (2*radius+1)^3 box. The non-strict comparison ensures that peaks centered between
        # two grid points (equal values on adjacent grid points) are found; such duplicates are merged below.
        # On a CUDA device, the maximum filter is evaluated by max_pool3d, otherwise (or if the GPU runs out
        # of memory) by the separable maximum filter in scipy.ndimage.
        idx = None
        if self._device.type == 'cuda':
            try:
                with torch.no_grad():
                    x    = torch.as_tensor(den, device=self._device)
                    thr  = self._density_threshold * torch.max(x)
                    xmax = F.max_pool3d(F.pad(x[None, None], (radius,) * 6, mode='circular'), kernel_size=2 * radius + 1, stride=1)[0, 0]
                    idx  = torch.nonzero((x >= xmax) & (x >= thr)).cpu().numpy()
                    del x, xmax
            except torch.cuda.OutOfMemoryError:
                idx = None
                torch.cuda.empty_cache()
        if idx is None:
            den_np = den.detach().cpu().numpy() if isinstance(den, torch.Tensor) else np.asarray(den)
            thr    = self._density_threshold * np.max(den_np)
            idx    = np.argwhere((den_np >= ndi.maximum_filter(den_np, size=2 * radius + 1, mode='wrap')) & (den_np >= thr))

        if idx.shape[0] == 0:
            atom_coord = np.array([]).reshape(0, 3)
            atom_data  = np.array([]).reshape(0, 1)
            return atom_coord, atom_data

        def _gather(field, flat):
            # Values of a field (numpy array or torch tensor) at flat grid indices
            if isinstance(field, torch.Tensor):
                return field.reshape(-1)[torch.as_tensor(flat, device=field.device)].detach().cpu().numpy().astype(float)
            return np.asarray(field).reshape(-1)[flat].astype(float)

        def _flat(ijk):
            return np.ravel_multi_index(tuple((ijk % shape).T), tuple(shape))

        # Sub-grid refinement of the maxima positions by parabolic interpolation along each axis
        coords = idx * ddiv
        f0     = _gather(den, _flat(idx))
        for ax in range(3):
            e     = np.zeros(3, dtype=int)
            e[ax] = 1
            fm    = _gather(den, _flat(idx - e))
            fp    = _gather(den, _flat(idx + e))
            curv  = fm - 2.0 * f0 + fp
            safe  = np.where(curv < 0.0, curv, -1.0)
            off   = np.where(curv < 0.0, 0.5 * (fm - fp) / safe, 0.0)
            coords[:, ax] += np.clip(off, -0.5, 0.5) * ddiv[ax]
        coords = np.mod(coords, dsize)
        coords[coords >= dsize] = 0.0 # Guard against round-off giving exactly the domain size

        # Merge maxima closer than the merge distance, accounting for periodicity of the domain
        if self._density_merge_distance > 0.0 and coords.shape[0] > 1:
            n      = coords.shape[0]
            pairs  = cKDTree(coords, boxsize=dsize).query_pairs(self._density_merge_distance, output_type='ndarray')
            graph  = coo_matrix((np.ones(pairs.shape[0], dtype=bool), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
            _, lab = connected_components(graph, directed=False)
            _, first, inverse = np.unique(lab, return_index=True, return_inverse=True)
            # Periodic cluster mean: average of the minimum-image offsets from the first member of each cluster
            offset  = coords - coords[first[inverse]]
            offset -= dsize * np.round(offset / dsize)
            counts  = np.bincount(inverse)
            mean_offset = np.column_stack([np.bincount(inverse, weights=offset[:, ax]) for ax in range(3)]) / counts[:, None]
            coords = np.mod(coords[first] + mean_offset, dsize)
            coords[coords >= dsize] = 0.0

        atom_coord = coords.astype(self._dtype_cpu, copy=False)

        # Field values at the atomic positions by local tri-quadratic (27-point Lagrange) interpolation,
        # consistent with the parabolic refinement of the positions
        g    = atom_coord / ddiv
        base = np.rint(g).astype(np.int64)
        t    = g - base
        w    = np.stack([0.5 * t * (t - 1.0), 1.0 - t**2, 0.5 * t * (t + 1.0)]) # (3 offsets, n atoms, 3 axes)
        stencil = [(a, b, c) for a in range(3) for b in range(3) for c in range(3)]
        flat    = np.stack([_flat(base + np.array([a - 1, b - 1, c - 1])) for a, b, c in stencil])
        weights = np.stack([w[a, :, 0] * w[b, :, 1] * w[c, :, 2] for a, b, c in stencil])
        def _interp(field):
            return np.sum(weights * _gather(field, flat), axis=0)

        columns = [_interp(den)]
        if ene is not None:
            columns.append(_interp(ene))
        if fields is not None:
            field_list = [fields] if (hasattr(fields, 'ndim') and fields.ndim == 3) else list(fields)
            columns.extend(_interp(field) for field in field_list)
        atom_data = np.column_stack(columns).astype(self._dtype_cpu, copy=False)

        if self._verbose:
            tend = time.time()
            print(f'Time to interpolate {atom_coord.shape[0]} density maxima: {tend-tstart:.3f} s')

        return atom_coord, atom_data

        # Sub-grid refinement of the maxima positions by parabolic interpolation along each axis
        coords = idx * ddiv
        f0     = den[tuple(idx.T)]
        for ax in range(3):
            e    = np.zeros(3, dtype=int)
            e[ax] = 1
            fm   = den[tuple(((idx - e) % shape).T)]
            fp   = den[tuple(((idx + e) % shape).T)]
            curv = fm - 2.0 * f0 + fp
            safe = np.where(curv < 0.0, curv, -1.0)
            off  = np.where(curv < 0.0, 0.5 * (fm - fp) / safe, 0.0)
            coords[:, ax] += np.clip(off, -0.5, 0.5) * ddiv[ax]
        coords = np.mod(coords, domain_size)
        coords[coords >= domain_size] = 0.0 # Guard against round-off giving exactly the domain size

        # Merge maxima closer than the merge distance, accounting for periodicity
        if self._density_merge_distance > 0.0 and coords.shape[0] > 1:
            pairs  = cKDTree(coords, boxsize=domain_size).query_pairs(self._density_merge_distance, output_type='ndarray')
            parent = np.arange(coords.shape[0])
            def _root(i):
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i
            for i, j in pairs:
                ri, rj = _root(i), _root(j)
                if ri != rj:
                    parent[rj] = ri
            roots = np.array([_root(i) for i in range(coords.shape[0])])
            _, first, inverse = np.unique(roots, return_index=True, return_inverse=True)
            # Periodic cluster mean: average the minimum-image offsets from the first member
            offset = coords - coords[first[inverse]]
            offset -= domain_size * np.round(offset / domain_size)
            counts = np.bincount(inverse)
            mean_offset = np.column_stack([np.bincount(inverse, weights=offset[:, ax]) for ax in range(3)]) / counts[:, None]
            coords = np.mod(coords[first] + mean_offset, domain_size)
            coords[coords >= domain_size] = 0.0

        atom_coord = coords.astype(self._dtype_cpu, copy=False)

        # Interpolate field values at the atomic positions (periodic spline interpolation)
        grid_pos = (atom_coord / ddiv).T
        def _interp(field):
            return ndi.map_coordinates(_to_numpy(field), grid_pos, order=max(1, int(self._density_interp_order)), mode='grid-wrap')

        columns = [_interp(den)]
        if ene is not None:
            columns.append(_interp(ene))
        if fields is not None:
            field_list = [fields] if (hasattr(fields, 'ndim') and fields.ndim == 3) else list(fields)
            columns.extend(_interp(field) for field in field_list)
        atom_data = np.column_stack(columns).astype(self._dtype_cpu, copy=False)

        if self._verbose:
            tend = time.time()
            print(f'Time to interpolate {atom_coord.shape[0]} density maxima: {tend-tstart:.3f} s')

        return atom_coord, atom_data
    
# =====================================================================================

    # def interpolate_density_maxima_BACKUP25050924(self, den, ene=None, pf=None):
    #         '''
    #         PURPOSE
    #             Find the coordinates of the maxima in the density field (='atom' positions)
    #             The domain is assumed to be defined such that all maxima
    #             have coordinates (x,y,z) >= (0,0,0).
    #             The density and, optionally, the energy and the phase field value(s)
    #             at the individual maxima are interpolated too.

    #         INPUT
    #             den                     Density field, [nx, ny, nz]
    #             ene                     Energy field, [nx, ny, nz]
    #             pf                      Optional list of phase fields, [nx, ny, nz]

    #         OUTPUT
    #             atom_coord              Coordinates of the density maxima, [nmaxima x 3]
    #             atom_data               Interpolated field values at the density maxima,
    #                                     [nmaxima x 2+nPhaseFields].
    #                                     The columns hold point data in the order:
    #                                     [den ene pf1 pf2 ... pfN]

    #         Last revision:
    #         H. Hallberg 2025-09-20
    #         '''

    #         if self._verbose: tstart = time.time()

    #         # Grid
    #         dx,dy,dz = self._ddiv

    #         size = 1 + 2 * self._density_interp_order
    #         footprint = np.ones((size, size, size))
    #         footprint[self._density_interp_order, self._density_interp_order, self._density_interp_order] = 0

    #         filtered = ndi.maximum_filter(den, footprint=footprint, mode='wrap')

    #         mask_local_maxima = den > filtered
    #         coords = np.asarray(np.where(mask_local_maxima),dtype=self._dtype_cpu).T

    #         # ndi.maximum_filter works in voxel coordinates, convert to physical coordinates
    #         coords[:,0] *= dx
    #         coords[:,1] *= dy
    #         coords[:,2] *= dz

    #         # Filter maxima based on density threshold
    #         max_den = np.max(den)
    #         valid_maxima = den[mask_local_maxima] >= (self._density_threshold * max_den)
    #         coords = coords[valid_maxima]

    #         denpos = den[mask_local_maxima][valid_maxima]
    #         if ene is not None:
    #             enepos = ene[mask_local_maxima][valid_maxima]

    #         # Merge maxima within the merge_distance
    #         if self._density_merge_distance > 0.0 and len(coords) > 0:
    #             tree = cKDTree(coords)
    #             clusters = tree.query_ball_tree(tree, r=self._density_merge_distance)
    #             unique_clusters = []
    #             seen = set()
    #             for cluster in clusters:
    #                 cluster = tuple(sorted(cluster))
    #                 if cluster not in seen:
    #                     seen.add(cluster)
    #                     unique_clusters.append(cluster)

    #             merged_coords = []
    #             merged_denpos = []
    #             merged_enepos = [] if ene is not None else None
    #             for cluster in unique_clusters:
    #                 cluster_coords = coords[list(cluster)]
    #                 cluster_denpos = denpos[list(cluster)]
    #                 merged_coords.append(np.mean(cluster_coords, axis=0))
    #                 merged_denpos.append(np.mean(cluster_denpos))
    #                 if ene is not None:
    #                     cluster_enepos = enepos[list(cluster)]
    #                     merged_enepos.append(np.mean(cluster_enepos))
    #             atom_coord = np.array(merged_coords)
    #             denpos = np.array(merged_denpos)
    #             if ene is not None:
    #                 enepos = np.array(merged_enepos)
    #         else:
    #             atom_coord = coords
    #             # denpos and enepos are already set above
    #             # Only set enepos if ene is not None
    #             if ene is not None:
    #                 enepos = enepos

    #         # Handle phase field(s), either as a list of fields or as a single field
    #         if pf is not None:
    #             # If pf is a single array, wrap it in a list
    #             if isinstance(pf, np.ndarray) and pf.ndim == 3:
    #                 pf_list = [pf]
    #             else:
    #                 pf_list = list(pf)
    #             nPf = len(pf_list)
    #             pfpos = np.zeros((coords.shape[0], nPf), dtype=self._dtype_cpu)
    #             for pfNr, phaseField in enumerate(pf_list):
    #                 pfpos[:, pfNr] = phaseField[mask_local_maxima][valid_maxima][:coords.shape[0]]
    #             if ene is not None:
    #                 atom_data = np.hstack((denpos[:, None], enepos[:, None], pfpos))
    #             else:
    #                 atom_data = np.hstack((denpos[:, None], pfpos))
    #         else:
    #             if ene is not None:
    #                 atom_data = np.hstack((denpos[:, None], enepos[:, None]))
    #             else:
    #                 atom_data = denpos[:, None]

    #         if self._verbose:
    #             tend = time.time()
    #             print(f'Time to interpolate {atom_coord.shape[0]} density maxima: {tend-tstart:.3f} s')

    #         return atom_coord, atom_data
    
# =====================================================================================

    def get_phase_field_contour(self, pf: Union[np.ndarray, torch.Tensor], pf_zoom: float = 1.0, evaluate_volume: bool = True) -> Union[Tuple[np.ndarray, float], np.ndarray]:
        """
        Find the iso-contour surface of a 3D phase field using marching cubes.
        
        Extracts iso-surfaces from 3D phase field data using the marching cubes
        algorithm, with optional volume calculation for enclosed regions.
        
        Parameters
        ----------
        pf : ndarray of float, shape (nx, ny, nz)
            3D phase field data for iso-surface extraction.
        pf_zoom : float, optional
            Zoom factor for spatial coarsening/refinement.
        evaluate_volume : bool, optional
            If True, calculates the volume enclosed by the iso-surface.
            
        Returns
        -------
        verts : ndarray of float, shape (n_vertices, 3)
            Vertices of the iso-surface triangulation.
        faces : ndarray of int, shape (n_faces, 3)
            Surface triangulation topology (vertex indices).
        volume : float, optional
            Volume enclosed by the iso-surface (only if evaluate_volume=True).
        """

        verts, faces, *_ = measure.marching_cubes(zoom(pf,pf_zoom), self._pf_iso_level, spacing=self._ddiv)
        verts            = verts / pf_zoom

        if evaluate_volume:
            v0 = verts[faces[:, 0]]
            v1 = verts[faces[:, 1]]
            v2 = verts[faces[:, 2]]
            cross_product  = np.cross(v1-v0, v2-v0)
            signed_volumes = np.einsum('ij,ij->i', v0, cross_product)
            volume         = np.abs(np.sum(signed_volumes) / 6.0)
            return verts, faces, volume
        else:
            return verts, faces

# =====================================================================================

    def get_rlv(self, struct: str, alat: float) -> np.ndarray:
        """
        Get the reciprocal lattice vectors for a crystal structure.
        
        Computes reciprocal lattice vectors for common crystal structures
        used in phase field crystal modeling.
        
        Parameters
        ----------
        struct : str
            Crystal structure type. Options: 'SC', 'BCC', 'FCC', 'DC'.
        alat : float
            Lattice parameter.
            
        Returns
        -------
        rlv : ndarray of float, shape (nrlv, 3)
            Reciprocal lattice vectors for the specified crystal structure.
            
        Raises
        ------
        ValueError
            If the crystal structure is not supported.
        """

        # Define reciprocal lattice vectors
        structures = {
                'SC': [
                    [ 1,  0,  0], [ 0,  1,  0], [ 0,  0,  1],
                    [-1,  0,  0], [ 0, -1,  0], [ 0,  0, -1]
                ],
                'BCC': [
                    [ 0,  1,  1], [ 0, -1,  1], [ 0,  1, -1], [ 0, -1, -1],
                    [ 1,  0,  1], [-1,  0,  1], [ 1,  0, -1], [-1,  0, -1],
                    [ 1,  1,  0], [-1,  1,  0], [ 1, -1,  0], [-1, -1,  0]
                ],
                'FCC': [
                    [ 1,  1,  1], [-1,  1,  1], [ 1, -1,  1], [ 1,  1, -1],
                    [-1, -1,  1], [ 1, -1, -1], [-1,  1, -1], [-1, -1, -1]
                ],
                'DC': [
                    [ 1,  1,  1], [-1,  1,  1], [ 1, -1,  1], [ 1,  1, -1],
                    [-1, -1,  1], [ 1, -1, -1], [-1,  1, -1], [-1, -1, -1],
                    [ 1,  1,  0], [-1,  1,  0], [ 1, -1,  0], [-1, -1,  0],
                    [ 1,  0,  1], [-1,  0,  1], [ 1,  0, -1], [-1,  0, -1],
                    [ 0,  1,  1], [ 0, -1,  1], [ 0,  1, -1], [ 0, -1, -1]
                ],
            }

        if struct.upper() not in structures:
            raise ValueError(f'Unsupported crystal structure ({struct.upper()}) in get_rlv')
        
        rlv = np.array(structures[struct], dtype=self._dtype_cpu)
        rlv = rlv * (2*np.pi/alat)

        return rlv

# =====================================================================================

    def evaluate_reciprocal_planes(self) -> torch.Tensor:
        """
        Establish reciprocal vectors/planes for a crystal structure.
        
        Computes reciprocal lattice plane spacing (d-spacing) and wave vectors
        for crystallographic planes. For cubic systems: d = a / sqrt(h² + k² + l²)
        where a is the lattice parameter, and reciprocal spacing is k = 2π/d.
        
        Returns
        -------
        k_plane : ndarray of float
            Reciprocal lattice plane spacings (wave vector magnitudes).
        n_plane : ndarray of int
            Number of symmetrical planes in each family.
        den_plane : ndarray of float
            Atomic density within each plane family.
            
        Raises
        ------
        ValueError
            If the crystal structure is not supported.
        ValueError
            If there are not enough peaks defined for the requested number of peaks.
            
        Notes
        -----
        For any family of lattice planes separated by distance d, there are
        reciprocal lattice points at intervals of 2π/d in reciprocal space.
        """

        k_plane   = np.zeros(self._npeaks, dtype=self._dtype_cpu)
        den_plane = np.zeros(self._npeaks, dtype=self._dtype_cpu)
        n_plane   = np.zeros(self._npeaks, dtype=int)

        # Define reciprocal vectors
        match self._struct.upper():
            case 'SC': #= SC in reciprocal space
                # {100}, {110}, {111}
                nvals = 3
                kpl   = (2*np.pi/self._alat) * np.array([1, np.sqrt(2), np.sqrt(3)], dtype=self._dtype_cpu)
                pl    = np.array([6, 12, 8], dtype=int)
                denpl = (1/self._alat**2) * np.array([1, 1/np.sqrt(2), 1/np.sqrt(3)], dtype=self._dtype_cpu)
            case 'BCC': # = FCC in reciprocal space
                # {110}, {200}       (...the next would be {211}, {220}, {310}, {222})
                nvals = 2
                kpl   = (2*np.pi/self._alat) * np.array([np.sqrt(2), 2], dtype=self._dtype_cpu)
                pl    = np.array([12, 6, 24], dtype=int)
                denpl = (1/self._alat**2) * np.array([2/np.sqrt(2), 1], dtype=self._dtype_cpu)
            case 'FCC': # = BCC in reciprocal space
                # {111}, {200}, {220}        (...the next would be {311}, {222})
                nvals = 3
                kpl   = (2*np.pi/self._alat) * np.array([np.sqrt(3), 2, np.sqrt(8)], dtype=self._dtype_cpu)
                pl    = np.array([8, 6, 12], dtype=int)
                denpl = (1/self._alat**2) * np.array([4/np.sqrt(3), 2, 4/np.sqrt(2)], dtype=self._dtype_cpu)
            case 'DC': # Diamond Cubic (3D)
                # {111}, {220}, {311}         (...the next would be {400}, {331}, {422}, {511})
                nvals = 3
                kpl   = (2*np.pi/self._alat) * np.array([np.sqrt(3), np.sqrt(8), np.sqrt(11)], dtype=self._dtype_cpu)
                pl    = np.array([8, 12, 24], dtype=int)                                                   
                denpl = (1/self._alat**2) * np.array([4/np.sqrt(3), 4/np.sqrt(2), 1.385641467389298], dtype=self._dtype_cpu)
            case _:
                raise ValueError(f'Unsupported crystal structure: struct={self._struct.upper()}')

        # Retrieve output data
        if nvals>=self._npeaks:
            k_plane   = kpl[0:self._npeaks]
            n_plane   = pl[0:self._npeaks]
            den_plane = denpl[0:self._npeaks]
        else:
            raise ValueError(f'Not enough peaks defined, npeaks={self._npeaks}')

        return k_plane, n_plane, den_plane

# =====================================================================================

    def evaluate_C2_d(self) -> torch.Tensor:
        """
        Establish the two-point correlation function for a crystal structure.
        
        Computes the two-point pair correlation function in Fourier space
        for the specified crystal structure using Gaussian peaks at 
        reciprocal lattice positions.
        
        Returns
        -------
        C2_d : torch.Tensor, shape (nx, ny, nz//2+1)
            Two-point pair correlation function on the computational device.
            
        Raises
        ------
        ValueError
            If C20_alpha is negative when C20_amplitude is non-zero.
        """

        # Get reciprocal planes
        kpl, npl, denpl = self.evaluate_reciprocal_planes()

        # Convert to PyTorch tensors and move to device
        kpl_d   = torch.tensor(kpl,   dtype=self._dtype_gpu, device=self._k2_d.device)
        denpl_d = torch.tensor(denpl, dtype=self._dtype_gpu, device=self._k2_d.device)
        alpha_d = torch.tensor(self._alpha, dtype=self._dtype_gpu, device=self._k2_d.device)
        npl_d   = torch.tensor(npl,   dtype=self._dtype_gpu, device=self._k2_d.device)

        # Evaluate the exponential pre-factor (Debye-Waller-like)
        DWF_d = torch.exp(-(self._sigma**2) * (kpl_d**2) / (2 * denpl_d * npl_d))

        # Precompute quantities
        denom_d   = 2 * alpha_d**2
        k2_sqrt_d = torch.sqrt(self._k2_d)

        # Zero-mode peak
        if self._C20_amplitude != 0.0:
            if self._C20_alpha < 0.0:
                raise ValueError("C20_alpha must be positive when C20_amplitude is non-zero.")
            zero_peak = self._C20_amplitude * torch.exp(-k2_sqrt_d ** 2 / self._C20_alpha)
        else:
            zero_peak = torch.zeros_like(k2_sqrt_d)

        # Use f_tmp_d as workspace (complex type)
        self._f_tmp_d.zero_()
        # Take real part for max operation
        self._f_tmp_d.real.copy_(zero_peak)

        # Compute the correlation function for all peaks
        if self._C20_amplitude < 0.0:
            # Envelope as the largest absolute value at each grid point. This is needed if the zero-mode
            # peak has a negative amplitude, but consumes slightly more memory
            for ipeak in range(self._npeaks):
                peak_val = DWF_d[ipeak] * torch.exp( -(k2_sqrt_d - kpl_d[ipeak]) ** 2 / denom_d[ipeak] )
                mask = peak_val.abs() > self._f_tmp_d.real.abs()
                self._f_tmp_d.real[mask] = peak_val[mask]
        else:
            for ipeak in range(self._npeaks):
                peak_val = DWF_d[ipeak] * torch.exp( -(k2_sqrt_d - kpl_d[ipeak]) ** 2 / denom_d[ipeak] )
                self._f_tmp_d.real = torch.maximum(self._f_tmp_d.real, peak_val)

        # Return the real part as the result
        C2_d = self._f_tmp_d.real.contiguous()

        return C2_d

# =====================================================================================

    def evaluate_directional_correlation_kernel(self, H0: np.ndarray, Rot: np.ndarray) -> torch.Tensor:
        """
        Establish directional correlation kernel for a crystal structure.
        
        Computes directional correlation kernels used in extended PFC models
        to introduce orientational dependence.
        
        Parameters
        ----------
        H0 : float
            Constant modulation of the peak height.
        Rot : ndarray of float, shape (3, 3) or None
            Lattice rotation matrix. If None, uses identity matrix.
            
        Returns
        -------
        H_d : torch.Tensor, shape (nx, ny, nz//2+1)
            Directional correlation kernel on the computational device.
        """

        if self._verbose: tstart = time.time()

        # Allocate output array
        f_H = np.zeros((self._nx, self._ny, self._nz_half), dtype=self._dtype_cpu)

        # Define reciprocal lattice vectors (RLV)
        rlv  = self.get_rlv(self._struct, self._alat)  # Shape: [nrlv, 3]
        nrlv = rlv.shape[0]
        
        # Gauss peak width parameters
        gamma = np.ones(nrlv, dtype=self._dtype_cpu)
        denom = 2 * gamma**2

        # Rotate the reciprocal lattice vectors
        rlv_rotated = np.dot(rlv, Rot.T)  # Shape: [nrlv, 3]

        # Create 3D grids for kx, ky, kz
        kx = self.get_k(self._nx, self._dx)
        ky = self.get_k(self._ny, self._dy)
        kz = self.get_k(self._nz, self._dz)
        KX, KY, KZ = np.meshgrid(kx, ky, kz[:self._nz_half], indexing='ij')

        # Loop over reciprocal lattice vectors (small dimension)
        for p in range(nrlv):
            # Compute squared differences for each reciprocal lattice vector
            diff_kx = (KX - rlv_rotated[p, 0])**2
            diff_ky = (KY - rlv_rotated[p, 1])**2
            diff_kz = (KZ - rlv_rotated[p, 2])**2

            # Compute the Gaussian contribution for this lattice vector
            Htestval = H0 * np.exp(-(diff_kx + diff_ky + diff_kz) / denom[p])

            # Update the directional correlation kernel by taking the maximum
            f_H = np.maximum(f_H, Htestval)

        f_H_d = torch.from_numpy(f_H).to(self._device) # Copy to GPU device
        f_H_d = f_H_d.contiguous()                     # Ensure that the tensor is contiguous in memory

        if self._verbose:
            tend = time.time()
            print(f'Time to evaluate directional convolution kernel: {tend-tstart:.3f} s')

        return f_H_d

# =====================================================================================

    def get_xtal_nearest_neighbors(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get nearest neighbor information for crystal structures.
        
        Computes nearest neighbor distances and coordination numbers
        for common crystal structures used in phase field crystal modeling.
        
        Returns
        -------
        nnb : ndarray of int
            Number of nearest and next-nearest neighbors.
        nnb_dist : ndarray of float
            Distances to the nearest and next-nearest neighbors.
            
        Raises
        ------
        ValueError
            If the crystal structure is not supported.
        """

        # Nearest and next nearest neighbor positions
        if self._struct.upper() == 'SC':
            # SC
            nnb_dist = self._alat * np.array([1.0, 1.0], dtype=self._dtype_cpu)
            nnb      = np.array([6, 12], dtype=int)
        elif self._struct.upper() == 'BCC':
            # BCC
            nnb_dist = self._alat * np.array([np.sqrt(3)/2, 1.0], dtype=self._dtype_cpu)
            nnb      = np.array([8, 6], dtype=int)
        elif self._struct.upper() == 'FCC':
            # FCC
            nnb_dist = self._alat * np.array([1/np.sqrt(2), 1.0, np.sqrt(3/2), np.sqrt(2), np.sqrt(5/2), np.sqrt(3), np.sqrt(7/2), 2.0], dtype=self._dtype_cpu)
            nnb      = np.array([12, 6, 24, 12, 24, 8, 48, 6], dtype=int)
        elif self._struct.upper() == 'DC':
            # DC
            nnb_dist = self._alat * np.array([np.sqrt(3)/4, 1/np.sqrt(2)], dtype=self._dtype_cpu)
            nnb      = np.array([4, 12], dtype=int)
        else:
            raise ValueError(f'Unsupported crystal structure: {self._struct}')

        return nnb, nnb_dist

# =====================================================================================

    def get_csp(self, pos: np.ndarray, normalize_csp: bool = False) -> np.ndarray:
        """
        Calculate the centro-symmetry parameter (CSP) for atoms.
        
        Computes CSP values for atoms in a 3D periodic domain to identify
        crystal defects and disorder. CSP quantifies deviation from
        centro-symmetric local environments.
        
        Parameters
        ----------
        pos : ndarray of float, shape (natoms, 3)
            3D coordinates of atoms.
        normalize_csp : bool, optional
            If True, normalizes CSP values to range [0,1].
            
        Returns
        -------
        csp : ndarray of float, shape (natoms,)
            Centro-symmetry parameter for each atom.
            
        References
        ----------
        C.L. Kelchner, S.J. Plimpton and J.C. Hamilton, Dislocation nucleation and defect
        structure during surface indentation, Phys. Rev. B, 58(17):11085-11088, 1998.
        https://doi.org/10.1103/PhysRevB.58.11085
        """

        if self._verbose:
            tstart = time.time()

        # Determine the number of nearest neighbors based on crystal structure
        nnb, _      = self.get_xtal_nearest_neighbors()
        n_neighbors = nnb[0]

        # Ensure n_neighbors is even for CSP calculation
        if n_neighbors % 2 != 0:
            n_neighbors += 1
            if self._verbose:
                print(f"Warning: Adjusted num_neighbors to {n_neighbors} (must be even for CSP)")

        # Generate periodic images more efficiently - only if needed for boundary atoms
        # For most atoms, neighbors are likely within the main domain
        offsets = np.array([[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)])
        periodic_images = np.vstack([pos + offset * self._domain_size for offset in offsets])

        # Create KDTree for efficient neighbor search
        tree = cKDTree(periodic_images)

        # Pre-compute triangular indices for efficiency (avoid recomputation in loop)
        triu_indices = np.triu_indices(n_neighbors, k=1)
        n_pairs = n_neighbors // 2
        
        # Vectorized neighbor finding for all atoms at once
        distances, indices = tree.query(pos, k=n_neighbors + 1)  # +1 to exclude self
        neighbor_indices = indices[:, 1:]  # Exclude the atom itself
        
        # Get all neighbor positions for all atoms at once
        all_neighbor_positions = periodic_images[neighbor_indices]  # Shape: (n_atoms, n_neighbors, 3)
        
        # Calculate relative positions for all atoms at once
        pos_expanded = pos[:, np.newaxis, :]  # Shape: (n_atoms, 1, 3)
        neighbors_rel = all_neighbor_positions - pos_expanded  # Shape: (n_atoms, n_neighbors, 3)
        
        # Vectorized CSP calculation for all atoms at once
        # Create pairwise sums for all atoms simultaneously
        neighbors_i   = neighbors_rel[:, :, np.newaxis, :]  # Shape: (n_atoms, n_neighbors, 1, 3)
        neighbors_j   = neighbors_rel[:, np.newaxis, :, :]  # Shape: (n_atoms, 1, n_neighbors, 3)
        pairwise_sums = neighbors_i + neighbors_j           # Shape: (n_atoms, n_neighbors, n_neighbors, 3)
        
        # Compute squared magnitudes for all pairs, all atoms
        pairwise_contributions = np.sum(pairwise_sums**2, axis=3)  # Shape: (n_atoms, n_neighbors, n_neighbors)
        
        # Extract upper triangular parts for all atoms at once
        pair_contributions_all = pairwise_contributions[:, triu_indices[0], triu_indices[1]]  # Shape: (n_atoms, n_unique_pairs)
        
        # Get the N/2 smallest contributions for each atom
        smallest_contributions = np.partition(pair_contributions_all, n_pairs - 1, axis=1)[:, :n_pairs]
        csp = np.sum(smallest_contributions, axis=1)

        # Normalize CSP values to the range [0, 1] if requested
        if normalize_csp:
            csp_min = np.min(csp)
            csp_max = np.max(csp)
            if csp_max > csp_min:
                csp = (csp - csp_min) / (csp_max - csp_min)
            else:
                csp = np.zeros_like(csp)

        if self._verbose:
            tend = time.time()
            print(f"Time to evaluate CSP for {pos.shape[0]} atoms: {tend-tstart:.3f} s")
            print(f"   Using {n_neighbors} neighbors for {self._struct} structure")
            print(f"   CSP range: [{np.min(csp):.6f}, {np.max(csp):.6f}]")
            print(f"   Mean CSP:   {np.mean(csp):.6f}")

        return csp

# =====================================================================================

    def interpolate_gb_from_phase_field(self, pf: Union[np.ndarray, torch.Tensor], search_direction: str = 'x') -> np.ndarray:
        """
        Interpolate grain-boundary points from a phase-field iso-contour.
        
        The GB position is defined as the first crossing of the iso-level
        ``pf_iso_level`` along the selected search direction. The search
        is periodic along the sweep axis, so the segment connecting the last and
        first grid point is also considered.
        
        Parameters
        ----------
        pf : ndarray of float, shape (nx, ny, nz)
            3D phase field data for GB interpolation.
        search_direction : str, optional
            Direction along which to search for the GB. Options: 'x', '-x', 'y', '-y', 'z', '-z'.
            
        Returns
        -------
        gb_point_coords : ndarray of float, shape (n_points, 3)
            Coordinates of grain-boundary points. For each line in the plane
            perpendicular to the search axis, one point is returned. If no
            crossing is found for a line, the coordinate in the search axis is
            NaN.
            
        Raises
        ------
        ValueError
            If search direction or phase-field shape is invalid.
        """
        
        if torch.is_tensor(pf):
            pf_np = pf.detach().cpu().numpy()
        else:
            pf_np = np.asarray(pf)

        expected_shape = (self._nx, self._ny, self._nz)
        if pf_np.shape != expected_shape:
            raise ValueError(f"Expected pf shape {expected_shape}, got {pf_np.shape}")

        direction = search_direction.strip().lower()
        if direction not in ('x', '-x', 'y', '-y', 'z', '-z'):
            raise ValueError(f"Unsupported search direction: {search_direction}")

        axis = {'x': 0, '-x': 0, 'y': 1, '-y': 1, 'z': 2, '-z': 2}[direction]
        forward = not direction.startswith('-')

        n_axis = expected_shape[axis]
        other_axes = [ax for ax in (0, 1, 2) if ax != axis]
        n0 = expected_shape[other_axes[0]]
        n1 = expected_shape[other_axes[1]]

        gb_point_coords = np.full((n0 * n1, 3), np.nan, dtype=self._dtype_cpu)
        tol = 1e-14

        for i0 in range(n0):
            for i1 in range(n1):
                point_nr = i0 * n1 + i1

                line_selector = [slice(None), slice(None), slice(None)]
                line_selector[other_axes[0]] = i0
                line_selector[other_axes[1]] = i1
                line = pf_np[tuple(line_selector)]

                coord = np.array([
                    np.nan,
                    np.nan,
                    np.nan
                ], dtype=self._dtype_cpu)
                coord[other_axes[0]] = i0 * self._ddiv[other_axes[0]]
                coord[other_axes[1]] = i1 * self._ddiv[other_axes[1]]

                k_values = range(n_axis) if forward else range(n_axis - 1, -1, -1)
                hit_found = False

                for k_a in k_values:
                    if forward:
                        k_b = (k_a + 1) % n_axis
                    else:
                        k_b = (k_a - 1) % n_axis

                    pf_a = line[k_a]
                    pf_b = line[k_b]
                    da = pf_a - self._pf_iso_level
                    db = pf_b - self._pf_iso_level

                    if abs(da) < tol:
                        t = 0.0
                    elif abs(db) < tol:
                        t = 1.0
                    elif da * db < 0.0:
                        t = (self._pf_iso_level - pf_a) / (pf_b - pf_a)
                    else:
                        continue

                    if forward:
                        k_iso = (k_a + t) % n_axis
                    else:
                        k_iso = (k_a - t) % n_axis

                    coord[axis] = k_iso * self._ddiv[axis]
                    hit_found = True
                    break

                if hit_found:
                    gb_point_coords[point_nr] = coord
                else:
                    # Keep transverse coordinates even if no crossing was found.
                    gb_point_coords[point_nr, other_axes[0]] = coord[other_axes[0]]
                    gb_point_coords[point_nr, other_axes[1]] = coord[other_axes[1]]

        return gb_point_coords

# =====================================================================================

    def minimum_periodic_domain_single_crystal(self, orientation: np.ndarray, alat: float = 1.0, struct: str = 'FCC', target_ddiv: float = 0.125) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Find the minimum periodic 3D domain for a single oriented crystal.

        The function estimates the smallest axis-aligned domain that is periodic
        for a crystal whose orientation is given by a rotation matrix.
        The returned grid divisions are chosen so the grid spacing in each direction
        does not exceed ``target_ddiv`` and the divisions remain even.

        Parameters
        ----------
        orientation : ndarray of float, shape (3, 3)
            Crystal orientation matrix that maps the crystal frame to the lab frame.
            This should be a proper rotation matrix (orthonormal with determinant +1).
        alat : float, optional
            Lattice parameter. Default is 1.0.
        struct : str, optional
            Crystal structure. Options: 'FCC', 'BCC', 'SC'. Default is 'FCC'.
        target_ddiv : float, optional
            Maximum allowed grid spacing. Default is 0.125.

        Returns
        -------
        min_domain_size : ndarray of float, shape (3,)
            Minimum periodic domain dimensions.
        min_ndiv : ndarray of int, shape (3,)
            Minimum number of divisions for the periodic domain.
        ddiv : ndarray of float, shape (3,)
            Actual grid spacing in each direction, which does not exceed ``target_ddiv``.

        Raises
        ------
        ValueError
            If orientation is invalid, the structure is unsupported, or a periodic
            domain cannot be determined.
        """

        orientation = np.asarray(orientation, dtype=self._dtype_cpu)
        if orientation.shape != (3, 3):
            raise ValueError(f"orientation must have shape (3, 3), got {orientation.shape}")
        if alat <= 0.0:
            raise ValueError(f"alat must be positive, got alat={alat}")
        if target_ddiv <= 0.0:
            raise ValueError(f"target_ddiv must be positive, got target_ddiv={target_ddiv}")

        # Guard against malformed orientation matrices to avoid silent geometry errors.
        if not np.allclose(orientation.T @ orientation, np.eye(3), atol=1e-10, rtol=0.0):
            raise ValueError("orientation must be orthonormal (R.T @ R = I).")
        if not np.isclose(np.linalg.det(orientation), 1.0, atol=1e-10, rtol=0.0):
            raise ValueError("orientation must have determinant +1.")

        struct_u = struct.upper()
        if struct_u == 'SC':
            primitive_vectors = np.array([
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ], dtype=self._dtype_cpu)
        elif struct_u == 'BCC':
            primitive_vectors = np.array([
                [0.5, 0.5, -0.5],
                [0.5, -0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ], dtype=self._dtype_cpu)
        elif struct_u == 'FCC':
            primitive_vectors = np.array([
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [0.5, 0.5, 0.0],
            ], dtype=self._dtype_cpu)
        else:
            raise ValueError(f"Unsupported crystal structure: {struct}")

        basis = (orientation @ (primitive_vectors * alat).T).T

        def _lcm(a: int, b: int) -> int:
            return abs(a * b) // np.gcd(a, b)

        def _reduce_integer_vector(values: np.ndarray) -> np.ndarray:
            values = np.asarray(values, dtype=int)
            nonzero = values[values != 0]
            if nonzero.size == 0:
                return values
            divisor = int(np.abs(nonzero[0]))
            for value in nonzero[1:]:
                divisor = int(np.gcd(divisor, int(np.abs(value))))
            if divisor > 1:
                values = values // divisor
            return values

        def _period_along_axis(axis_index: int) -> float:
            # If t = n @ basis is parallel to a lab axis, then n = L * w,
            # where w is the corresponding row of inv(basis). We search for the
            # smallest L that makes all components of n integers.
            inv_basis = np.linalg.inv(basis)
            w = inv_basis[axis_index, :]

            tol = 1e-12
            nonzero = np.where(np.abs(w) > tol)[0]
            if nonzero.size == 0:
                raise ValueError(f"Could not determine a periodic translation along axis {axis_index}.")

            ref_idx = nonzero[np.argmax(np.abs(w[nonzero]))]
            ref = w[ref_idx]
            if np.abs(ref) < tol:
                raise ValueError(f"Could not determine a periodic translation along axis {axis_index}.")

            max_denominator = 4096
            for _ in range(4):
                ratios = w / ref
                rational_parts = []
                for ratio in ratios:
                    if np.abs(ratio) < tol:
                        rational_parts.append(Fraction(0, 1))
                    else:
                        rational_parts.append(Fraction(float(ratio)).limit_denominator(max_denominator))

                common_den = 1
                for frac in rational_parts:
                    common_den = _lcm(common_den, frac.denominator)

                integer_direction = np.array([
                    frac.numerator * (common_den // frac.denominator)
                    for frac in rational_parts
                ], dtype=int)
                integer_direction = _reduce_integer_vector(integer_direction)

                scale = integer_direction[ref_idx] / ref
                candidate = scale * w
                if np.allclose(candidate, np.rint(candidate), atol=1e-8, rtol=0.0):
                    return float(np.abs(scale))

                max_denominator *= 4

            raise ValueError(
                f"Could not find a commensurate periodic length along axis {axis_index} for struct={struct_u} and the provided orientation matrix."
            )

        min_domain_size = np.empty(3, dtype=self._dtype_cpu)
        min_ndiv = np.empty(3, dtype=int)

        for axis_index in range(3):
            min_domain_size[axis_index] = _period_along_axis(axis_index)
            ndiv_axis = int(np.ceil(min_domain_size[axis_index] / target_ddiv))
            if ndiv_axis < 2:
                ndiv_axis = 2
            if ndiv_axis % 2 != 0:
                ndiv_axis += 1
            min_ndiv[axis_index] = ndiv_axis

        return min_domain_size, min_ndiv, min_domain_size / min_ndiv

# =====================================================================================

    def minimum_periodic_domain_bicrystal(self, axis: np.ndarray, angle: float, alat: float = 1.0, struct: str = 'FCC', target_ddiv: float = 0.125, gb_type: str = 'tilt') -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Find the minimum periodic 3D domain for a given crystal structure and
        grain boundary configuration.

        The function estimates the smallest axis-aligned domain that is periodic
        after rotating a crystal by ``angle`` around the GB axis ``[h k l]``.
        The returned grid divisions are chosen so the grid spacing in each direction
        does not exceed ``target_ddiv`` and the divisions remain even.

        Parameters
        ----------
        axis : ndarray of float, shape (3,)
            Grain-boundary axis given by Miller indices ``[h k l]``.
            For ``gb_type='tilt'``, this is the tilt axis.
            For ``gb_type='twist'``, this is the twist axis (parallel to GB normal).
        angle : float
            Rotation angle in radians.
        alat : float, optional
            Lattice parameter. Default is 1.0.
        struct : str, optional
            Crystal structure. Options: 'FCC', 'BCC', 'SC'. Default is 'FCC'.
        target_ddiv : float, optional
            Maximum allowed grid spacing. Default is 0.125.
        gb_type : str, optional
            Type of grain boundary. Options: 'tilt', 'twist'. Default is 'tilt'.

        Returns
        -------
        min_domain_size : ndarray of float, shape (3,)
            Minimum periodic domain dimensions.
        min_ndiv : ndarray of int, shape (3,)
            Minimum number of divisions for the periodic domain.
        ddiv : ndarray of float, shape (3,)
            Actual grid spacing in each direction, which does not exceed ``target_ddiv``.
        g1 : ndarray of float, shape (3, 3)
            Rotation matrix for crystal 1, rotated by ``+angle`` around ``[h k l]``.
        g2 : ndarray of float, shape (3, 3)
            Rotation matrix for crystal 2, rotated by ``-angle`` around ``[h k l]``.

        Raises
        ------
        ValueError
            If the axis is invalid, the structure is unsupported, or a periodic
            domain cannot be determined.
        """

        axis = np.asarray(axis, dtype=self._dtype_cpu).reshape(3)
        axis_norm = np.linalg.norm(axis)
        if axis_norm == 0.0:
            raise ValueError("Rotation axis must be non-zero.")
        if alat <= 0.0:
            raise ValueError(f"alat must be positive, got alat={alat}")
        if target_ddiv <= 0.0:
            raise ValueError(f"target_ddiv must be positive, got target_ddiv={target_ddiv}")

        gb_type_u = gb_type.lower()
        if gb_type_u not in ('tilt', 'twist'):
            raise ValueError(f"Unsupported gb_type: {gb_type}. Use 'tilt' or 'twist'.")

        struct_u = struct.upper()
        if struct_u == 'SC':
            primitive_vectors = np.array([
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ], dtype=self._dtype_cpu)
        elif struct_u == 'BCC':
            primitive_vectors = np.array([
                [0.5, 0.5, -0.5],
                [0.5, -0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ], dtype=self._dtype_cpu)
        elif struct_u == 'FCC':
            primitive_vectors = np.array([
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [0.5, 0.5, 0.0],
            ], dtype=self._dtype_cpu)
        else:
            raise ValueError(f"Unsupported crystal structure: {struct}")

        # Rotate the crystal basis using Rodrigues' formula.
        # For both symmetric tilt and symmetric twist boundaries, the two crystals
        # are represented by equal and opposite rotations around ``axis``.
        axis_unit = axis / axis_norm
        ux, uy, uz = axis_unit
        c = np.cos(angle)
        s = np.sin(angle)
        one_c = 1.0 - c
        rot = np.array([
            [c + ux * ux * one_c,      ux * uy * one_c - uz * s, ux * uz * one_c + uy * s],
            [uy * ux * one_c + uz * s,  c + uy * uy * one_c,      uy * uz * one_c - ux * s],
            [uz * ux * one_c - uy * s,  uz * uy * one_c + ux * s, c + uz * uz * one_c     ],
        ], dtype=self._dtype_cpu)

        basis = (rot @ (primitive_vectors * alat).T).T

        # Rotation matrices for the two crystals (±angle around the GB axis [h k l]).
        g1 = rot.copy()
        g2 = np.array([
            [c + ux * ux * one_c,      ux * uy * one_c + uz * s, ux * uz * one_c - uy * s],
            [uy * ux * one_c - uz * s,  c + uy * uy * one_c,      uy * uz * one_c + ux * s],
            [uz * ux * one_c + uy * s,  uz * uy * one_c - ux * s, c + uz * uz * one_c     ],
        ], dtype=self._dtype_cpu)

        def _lcm(a: int, b: int) -> int:
            return abs(a * b) // np.gcd(a, b)

        def _reduce_integer_vector(values: np.ndarray) -> np.ndarray:
            values = np.asarray(values, dtype=int)
            nonzero = values[values != 0]
            if nonzero.size == 0:
                return values
            divisor = int(np.abs(nonzero[0]))
            for value in nonzero[1:]:
                divisor = int(np.gcd(divisor, int(np.abs(value))))
            if divisor > 1:
                values = values // divisor
            return values

        def _period_along_axis(axis_index: int) -> float:
            # If t = n @ basis is parallel to a lab axis, then n = L * w,
            # where w is the corresponding row of inv(basis). We search for the
            # smallest L that makes all components of n integers.
            inv_basis = np.linalg.inv(basis)
            w = inv_basis[axis_index, :]

            tol = 1e-12
            nonzero = np.where(np.abs(w) > tol)[0]
            if nonzero.size == 0:
                raise ValueError(f"Could not determine a periodic translation along axis {axis_index}.")

            ref_idx = nonzero[np.argmax(np.abs(w[nonzero]))]
            ref = w[ref_idx]
            if np.abs(ref) < tol:
                raise ValueError(f"Could not determine a periodic translation along axis {axis_index}.")

            max_denominator = 4096
            for _ in range(4):
                ratios = w / ref
                rational_parts = []
                for ratio in ratios:
                    if np.abs(ratio) < tol:
                        rational_parts.append(Fraction(0, 1))
                    else:
                        rational_parts.append(Fraction(float(ratio)).limit_denominator(max_denominator))

                common_den = 1
                for frac in rational_parts:
                    common_den = _lcm(common_den, frac.denominator)

                integer_direction = np.array([
                    frac.numerator * (common_den // frac.denominator)
                    for frac in rational_parts
                ], dtype=int)
                integer_direction = _reduce_integer_vector(integer_direction)

                scale = integer_direction[ref_idx] / ref
                candidate = scale * w
                if np.allclose(candidate, np.rint(candidate), atol=1e-8, rtol=0.0):
                    return float(np.abs(scale))

                max_denominator *= 4

            raise ValueError(
                f"Could not find a commensurate periodic length along axis {axis_index} for struct={struct_u} and angle={np.rad2deg(angle):.3f} degrees."
            )

        min_domain_size = np.empty(3, dtype=self._dtype_cpu)
        min_ndiv = np.empty(3, dtype=int)

        for axis_index in range(3):
            min_domain_size[axis_index] = _period_along_axis(axis_index)
            ndiv_axis = int(np.ceil(min_domain_size[axis_index] / target_ddiv))
            if ndiv_axis < 2:
                ndiv_axis = 2
            if ndiv_axis % 2 != 0:
                ndiv_axis += 1
            min_ndiv[axis_index] = ndiv_axis

        return min_domain_size, min_ndiv, min_domain_size / min_ndiv, g1, g2

# =====================================================================================

    def get_csl_config(self, axis: Union[List[int], np.ndarray], max_csl: int, struct: str = 'FCC', gb_type: str = 'tilt') -> List[Dict[str, Any]]:
        """
        Generate candidate CSL configurations for symmetric tilt or twist
        grain boundaries.

        The returned list contains candidate misorientation angles and associated
        GB normals ``[u v w]`` for a specified GB axis ``[h k l]``. The list can be used to pick
        a commensurate angle and then call ``minimum_periodic_domain`` with
        ``angle = theta/2``.

        The CSL rotations about ``[h k l]`` are generated from coprime integer
        pairs ``(m, n)`` as ``tan(theta/2) = n*sqrt(N)/m`` and
        ``Sigma = (m^2 + N*n^2)/2^k``, with ``N = h^2 + k^2 + l^2`` and ``2^k``
        the largest power of two dividing ``m^2 + N*n^2`` (Sigma is always odd).
        Symmetry-equivalent configurations are removed so that only one
        representative (the one with the smallest ``theta``) is returned. For
        tilt boundaries, configurations are equivalent if they share Sigma and
        the ``{u v w}`` family of the GB plane, giving e.g. ``theta`` in
        (0, 90] deg for ``[001]``, (0, 180) deg for ``[110]`` and (0, 60] deg
        for ``[111]``. For twist boundaries, equivalence follows from the
        rotational symmetry about the axis and ``theta -> -theta``, giving e.g.
        (0, 45] deg for ``[001]``, (0, 90] deg for ``[110]`` and (0, 60] deg
        for ``[111]``. Sigma = 1 configurations are excluded.

        Parameters
        ----------
        axis : array_like of int, shape (3,)
            Boundary-defining axis ``[h k l]``.
            For ``gb_type='tilt'``, this is the tilt axis.
            For ``gb_type='twist'``, this is the twist axis (parallel to GB normal).
        max_csl : int
            Maximum CSL number (Sigma) to include.
        struct : str, optional
            Crystal structure. Options: 'FCC', 'BCC', 'SC'. Sigma values are
            identical for all cubic Bravais lattices, so this argument is only
            validated.
        gb_type : str, optional
            Type of grain boundary. Options: 'tilt', 'twist'. Default is 'tilt'.

        Returns
        -------
        csl_list : list of dict
            Each item contains:
            - 'theta' (radians)
            - 'theta_deg' (degrees)
            - 'gb_normal' (list [u, v, w])
            - 'csl' (Sigma)
            - 'pair' (integer generator pair (m, n))
            - 'axis' (list [h, k, l])
            - 'gb_type' ('tilt' or 'twist')
        """

        if max_csl < 1:
            raise ValueError(f"max_csl must be >= 1, got max_csl={max_csl}")

        struct_u = struct.upper()
        if struct_u not in ('FCC', 'BCC', 'SC'):
            raise ValueError(f"Unsupported crystal structure: {struct}")

        gb_type_u = gb_type.lower()
        if gb_type_u not in ('tilt', 'twist'):
            raise ValueError(f"Unsupported gb_type: {gb_type}. Use 'tilt' or 'twist'.")

        axis = np.asarray(axis, dtype=int).reshape(3)
        if np.all(axis == 0):
            raise ValueError("axis must be non-zero.")

        def _reduce_int_vector(vec: np.ndarray) -> np.ndarray:
            vec = np.asarray(vec, dtype=int)
            nonzero = vec[vec != 0]
            if nonzero.size == 0:
                return vec
            g = int(np.abs(nonzero[0]))
            for val in nonzero[1:]:
                g = int(np.gcd(g, int(np.abs(val))))
            if g > 1:
                vec = vec // g
            for val in vec:
                if val != 0:
                    if val < 0:
                        vec = -vec
                    break
            return vec

        axis = _reduce_int_vector(axis)

        # Build an integer basis in the plane perpendicular to the tilt axis.
        trial_basis = [
            np.array([1, 0, 0], dtype=int),
            np.array([0, 1, 0], dtype=int),
            np.array([0, 0, 1], dtype=int),
        ]

        p = None
        for e in trial_basis:
            cand = np.cross(axis, e)
            if np.any(cand != 0):
                p = _reduce_int_vector(cand)
                break
        if p is None:
            raise ValueError(f"Could not construct a perpendicular basis for axis={axis.tolist()}")

        q = np.cross(axis, p)  # not reduced: |q| = sqrt(N)*|p| is required below

        # Coincidence site lattice theory for cubic lattices (Ranganathan 1966; Grimmer 1974):
        # every CSL rotation about [hkl] (N = h^2 + k^2 + l^2) is generated by an integer
        # pair (m, n) with gcd(m, n) = 1 through
        #     tan(theta/2) = n*sqrt(N)/m,   Sigma = (m^2 + N*n^2) / 2^k,
        # where 2^k is the largest power of two dividing m^2 + N*n^2 (Sigma is always odd).
        # Sigma is the same for the SC, BCC and FCC Bravais lattices.
        N = int(np.dot(axis, axis))
        max_m = int(np.floor(2.0 * np.sqrt(max_csl))) + 1
        max_n = int(np.floor(2.0 * np.sqrt(max_csl / N))) + 1

        # Proper rotations of the cubic point group (signed permutation matrices, det = +1).
        cubic_rotations = []
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((1, -1), repeat=3):
                R = np.zeros((3, 3), dtype=int)
                for row, (col, sgn) in enumerate(zip(perm, signs)):
                    R[row, col] = sgn
                if round(np.linalg.det(R)) == 1:
                    cubic_rotations.append(R)
        # Order of the rotational symmetry about the axis (4 for <100>, 3 for <111>,
        # 2 for <110>, 1 otherwise).
        k_axis = sum(1 for R in cubic_rotations if np.array_equal(R @ axis, axis))
        period_deg = 360.0 / k_axis

        best = {}
        for m in range(1, max_m + 1):
            for n in range(1, max_n + 1):
                if np.gcd(m, n) != 1:
                    continue

                sigma = m * m + N * n * n
                while sigma % 2 == 0:
                    sigma //= 2

                # Sigma = 1 corresponds to the identity (or a pure symmetry operation).
                if sigma == 1 or sigma > max_csl:
                    continue

                theta = 2.0 * np.arctan2(n * np.sqrt(N), m)

                if gb_type_u == 'tilt':
                    # Symmetric tilt GB plane: bisector at theta/2 from p in the plane
                    # perpendicular to the axis.
                    normal = _reduce_int_vector(m * p + n * q)
                    # Equivalent boundaries share Sigma and the {uvw} family of the GB plane.
                    key = (int(sigma), tuple(sorted(np.abs(normal).tolist())))
                else:
                    # Symmetric twist GB: normal parallel to the twist axis. Equivalent
                    # twist angles follow from the k-fold symmetry about the axis and
                    # from theta -> -theta (interchanging the two grains).
                    normal = axis.copy()
                    theta_red = np.mod(np.rad2deg(theta), period_deg)
                    theta_red = min(theta_red, period_deg - theta_red)
                    if theta_red < 1e-9:
                        continue
                    key = (int(sigma), round(float(theta_red), 9))

                # Keep the representative with the smallest misorientation angle, which
                # places all results in the fundamental interval for the given axis
                # (e.g. (0, 90] deg for [001] tilt, (0, 45] deg for [001] twist).
                if key in best and best[key]['theta'] <= theta:
                    continue

                best[key] = {
                    'theta': float(theta),
                    'theta_deg': float(np.rad2deg(theta)),
                    'gb_normal': normal.tolist(),
                    'csl': int(sigma),
                    'pair': (int(m), int(n)),
                    'axis': axis.tolist(),
                    'gb_type': gb_type_u,
                }

        csl_list = sorted(best.values(), key=lambda item: (item['theta'], item['csl']))

        return csl_list

# =====================================================================================

    def expand_minimum_domain(self, min_domain_size: np.ndarray, min_ndiv: np.ndarray, target_domain_size: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Repeat a minimum domain size, required for 3D periodicity, to match a
        target domain size.

        The returned grid parameters are adjusted to provide the closest possible
        match to the target domain size, without being smaller.

        Parameters
        ----------
        min_domain_size : ndarray of float, shape (3,)
            Minimum periodic domain size in each direction (e.g. output from
            ``minimum_periodic_domain``).
        min_ndiv : ndarray of int, shape (3,)
            Minimum number of grid divisions for ``min_domain_size`` (e.g. output
            from ``minimum_periodic_domain``).
        target_domain_size : ndarray of float, shape (3,)
            Desired domain size in each direction.

        Returns
        -------
        domain_size_exp : ndarray of float, shape (3,)
            Adjusted domain size in each direction.
        ndiv_exp : ndarray of int, shape (3,)
            Adjusted number of grid divisions in each direction.

        Raises
        ------
        ValueError
            If input shapes are invalid, if any target domain component is
            non-positive, or if any minimum domain/grid component is non-positive.
        """

        min_domain_size    = np.asarray(min_domain_size, dtype=self._dtype_cpu).reshape(3)
        min_ndiv           = np.asarray(min_ndiv, dtype=int).reshape(3)
        target_domain_size = np.asarray(target_domain_size, dtype=self._dtype_cpu).reshape(3)

        if np.any(min_domain_size <= 0.0):
            raise ValueError("min_domain_size must be positive in all directions.")
        if np.any(min_ndiv <= 0):
            raise ValueError("min_ndiv must be positive in all directions.")
        if np.any(target_domain_size <= 0.0):
            raise ValueError("target_domain_size must be positive in all directions.")

        # Repeat each minimum periodic cell enough times to avoid undershooting
        # (with a tolerance for round-off, e.g. a period of 0.9999999999999998 for a target of 1)
        nrep = np.ceil(target_domain_size / min_domain_size - 1.0e-9).astype(int)
        nrep = np.maximum(nrep, 1)

        domain_size_exp = min_domain_size * nrep
        ndiv_exp        = min_ndiv * nrep

        return domain_size_exp, ndiv_exp, nrep

# =====================================================================================

    def get_atom_bond_data(self, atom_coord: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Evaluate min/max neighbor bond angles and bond lengths for each atom
        in a set of atoms.

        The neighbor search is performed with periodic boundary conditions in all
        three directions using the simulation domain size.

        Parameters
        ----------
        atom_coord : ndarray of float, shape (n_atoms, 3)
            Coordinates of the atoms.

        Returns
        -------
        bond_angles : ndarray of float, shape (2, n_atoms)
            Min/Max neighbor bond angles for each atom.
        bond_lengths : ndarray of float, shape (2, n_atoms)
            Min/Max neighbor bond lengths for each atom.
        """

        atom_coord = np.asarray(atom_coord, dtype=self._dtype_cpu)
        if atom_coord.ndim != 2 or atom_coord.shape[1] != 3:
            raise ValueError(f"Expected atom_coord shape (n_atoms, 3), got {atom_coord.shape}")

        n_atoms = atom_coord.shape[0]
        bond_angles = np.zeros((2, n_atoms), dtype=self._dtype_cpu)
        bond_lengths = np.zeros((2, n_atoms), dtype=self._dtype_cpu)
        if n_atoms < 2:
            return bond_angles, bond_lengths

        # Determine the number of nearest neighbors based on crystal structure.
        nnb, _ = self.get_xtal_nearest_neighbors()
        n_neighbors = int(nnb[0])
        n_neighbors = min(n_neighbors, n_atoms - 1)
        if n_neighbors < 1:
            return bond_angles, bond_lengths

        # cKDTree periodic mode requires points wrapped to [0, boxsize).
        boxsize = np.asarray(self._domain_size, dtype=self._dtype_cpu)
        if np.any(boxsize <= 0.0):
            raise ValueError(f"Invalid periodic domain size: {boxsize}")
        coords = np.mod(atom_coord, boxsize)

        tree = cKDTree(coords, boxsize=boxsize)
        _, indices = tree.query(coords, k=n_neighbors + 1)

        # Neighbor vectors with minimum-image convention.
        neighbor_idx = indices[:, 1:]
        center = coords[:, None, :]
        neighbor = coords[neighbor_idx]
        vec = neighbor - center
        vec -= boxsize[None, None, :] * np.round(vec / boxsize[None, None, :])

        lengths = np.linalg.norm(vec, axis=2)
        bond_lengths[0, :] = np.min(lengths, axis=1)
        bond_lengths[1, :] = np.max(lengths, axis=1)

        if n_neighbors < 2:
            return bond_angles, bond_lengths

        # Vectorized pair-angle evaluation among all neighbor pairs.
        eps = np.finfo(self._dtype_cpu).eps
        unit = np.zeros_like(vec)
        nonzero = lengths > eps
        unit[nonzero] = vec[nonzero] / lengths[nonzero, None]

        cos_all = np.einsum('ijk,ilk->ijl', unit, unit)
        tri = np.triu_indices(n_neighbors, k=1)
        cos_pairs = np.clip(cos_all[:, tri[0], tri[1]], -1.0, 1.0)

        valid_pairs = nonzero[:, tri[0]] & nonzero[:, tri[1]]
        ang_pairs = np.arccos(cos_pairs)
        ang_pairs[~valid_pairs] = np.nan

        has_valid = np.any(valid_pairs, axis=1)
        if np.any(has_valid):
            bond_angles[0, has_valid] = np.nanmin(ang_pairs[has_valid], axis=1)
            bond_angles[1, has_valid] = np.nanmax(ang_pairs[has_valid], axis=1)

        return bond_angles, bond_lengths

# =====================================================================================


    def rotation_map_vector_to_x(self, n, eps=1.0e-14) -> np.ndarray:
        """
        Construct a rotation matrix A such that

            A @ n = e_x,

        where e_x = [1, 0, 0].

        Parameters
        ----------
        n : ndarray of float, shape (3,)
            Vector to be rotated to align with the x-axis.
        eps : float, optional
            Tolerance for numerical comparisons (default is 1.0e-14).

        Returns
        -------
        A : ndarray of float, shape (3, 3)
            Rotation matrix such that A @ n = e_x.
        """
        n = np.asarray(n, dtype=float)
        n = n / np.linalg.norm(n)

        ex = np.array([1.0, 0.0, 0.0])

        c = np.dot(n, ex)

        if c > 1.0 - eps:
            return np.eye(3)

        if c < -1.0 + eps:
            return np.array([
                [-1.0,  0.0,  0.0],
                [ 0.0,  1.0,  0.0],
                [ 0.0,  0.0, -1.0],
            ])

        v = np.cross(n, ex)
        s = np.linalg.norm(v)

        vx = np.array([
            [0.0,   -v[2],  v[1]],
            [v[2],   0.0, -v[0]],
            [-v[1], v[0],  0.0],
        ])

        A = np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))

        return A

# =====================================================================================
    def ideal_plane_spacing(self, rot: np.ndarray, direction: Union[str, List[float], np.ndarray] = 'x',
                            alat: Optional[float] = None, struct: Optional[str] = None, nmax: int = 12) -> float:
        """
        Spacing of the lattice planes normal to a given direction, for an unstrained crystal.

        Parameters
        ----------
        rot : ndarray of float, shape (3,3)
            Crystal orientation, using the same convention as the crystal rotations
            passed to `do_bicrystal()` (maps crystal to lab coordinates, r = rot @ c).
        direction : {'x', 'y', 'z'} or array_like of float, shape (3,), optional
            Direction normal to the lattice planes, in the lab frame. Default is 'x'.
        alat : float, optional
            Lattice parameter. Defaults to the lattice parameter of the simulation.
        struct : {'FCC', 'BCC', 'SC'}, optional
            Crystal structure. Defaults to the crystal structure of the simulation.
        nmax : int, optional
            Range of lattice vectors searched, in units of the lattice parameter.

        Returns
        -------
        float
            Plane spacing, i.e. the smallest positive projection of a lattice
            vector on the direction.

        Raises
        ------
        ValueError
            If the crystal structure is not supported, or if no lattice planes
            normal to the direction are found within the search range (the
            direction must be a rational lattice direction, as for the normal
            of a CSL grain boundary).
        """
        alat   = self._alat if alat is None else alat
        struct = self._struct if struct is None else struct
        if isinstance(direction, str):
            axes = {'x': 0, 'y': 1, 'z': 2}
            if direction.lower() not in axes:
                raise ValueError(f"direction must be 'x', 'y', 'z' or a vector, got '{direction}'")
            d = np.eye(3)[axes[direction.lower()]]
        else:
            d = np.asarray(direction, dtype=float).reshape(3)
            d = d / np.linalg.norm(d)
        n = d @ np.asarray(rot, dtype=float)                       # Direction in crystal coordinates

        # Lattice vectors, in units of alat/2
        h = np.arange(-2*nmax, 2*nmax + 1)
        c = np.stack(np.meshgrid(h, h, h, indexing='ij'), axis=-1).reshape(-1, 3)
        match struct.upper():
            case 'FCC':
                c = c[np.sum(c, axis=1) % 2 == 0]
            case 'BCC':
                c = c[(c[:, 0] % 2 == c[:, 1] % 2) & (c[:, 1] % 2 == c[:, 2] % 2)]
            case 'SC':
                c = c[np.all(c % 2 == 0, axis=1)]
            case _:
                raise ValueError(f'Unsupported crystal structure: {struct}')

        # Smallest positive projection on the direction
        p = np.abs(c @ n) * alat / 2
        p = p[p > 1.0e-8 * alat]
        spacing = p.min()
        if spacing < 1.0e-3 * alat:
            raise ValueError(f"No lattice planes normal to {d} found within the search range (nmax={nmax})")
        return float(spacing)

# =====================================================================================

    def measure_grain_strain(self, atom_coord: np.ndarray, gb_pos: Union[List[float], np.ndarray],
                             plane_spacing: Union[float, List[float], np.ndarray], axis: Union[str, int] = 'x',
                             margin: float = 10.0, min_planes: int = 10) -> np.ndarray:
        """
        Uniform strain of the grains of a periodic multicrystal, normal to its grain boundaries.

        The grain boundaries are assumed to be planar and normal to a coordinate
        axis, at the positions `gb_pos` along that axis. The grains are the
        regions between consecutive grain boundaries, including the one across
        the periodic boundary of the domain. In each grain, the positions of the
        lattice planes normal to the axis are identified from the atom coordinates
        (excluding a margin on either side of the grain boundaries), and the strain
        is evaluated from a linear fit of the plane positions, relative to the
        unstrained plane spacing.

        Parameters
        ----------
        atom_coord : ndarray of float, shape (natoms,3)
            Atom coordinates, e.g. from `interpolate_density_maxima()`.
        gb_pos : array_like of float
            Positions of the grain boundaries along the axis (any order).
        plane_spacing : float or array_like of float
            Unstrained spacing of the lattice planes normal to the axis, e.g. from
            `ideal_plane_spacing()`. A single value for all grains, or one value per
            grain, in the order of the returned strains.
        axis : {'x', 'y', 'z'} or {0, 1, 2}, optional
            Coordinate axis normal to the grain boundaries. Default is 'x'.
        margin : float, optional
            Distance from the grain boundaries excluded from the evaluation.
        min_planes : int, optional
            Minimum number of lattice planes needed in a grain to evaluate its strain.

        Returns
        -------
        eps : ndarray of float, shape (ngb,)
            Strain of each grain along the axis. Grain i lies between the i:th and
            the (i+1):th grain boundary, in order of increasing position, and the
            last grain lies across the periodic boundary of the domain. NaN for
            grains with fewer than `min_planes` lattice planes in their interior.

        Raises
        ------
        ValueError
            If the axis is invalid, if no grain boundary positions are given, or
            if the number of plane spacings does not match the number of grains.
        """
        axes = {'x': 0, 'y': 1, 'z': 2}
        if isinstance(axis, str):
            if axis.lower() not in axes:
                raise ValueError(f"axis must be 'x', 'y', 'z', 0, 1 or 2, got '{axis}'")
            axis = axes[axis.lower()]
        elif axis not in (0, 1, 2):
            raise ValueError(f"axis must be 'x', 'y', 'z', 0, 1 or 2, got {axis}")
        L = float(self._domain_size[axis])

        g = np.sort(np.mod(np.asarray(gb_pos, dtype=float).reshape(-1), L))
        if g.size == 0:
            raise ValueError("At least one grain boundary position is needed")
        spacing = np.broadcast_to(np.asarray(plane_spacing, dtype=float), (g.size,)) if np.ndim(plane_spacing) == 0 \
                  else np.asarray(plane_spacing, dtype=float).reshape(-1)
        if spacing.size != g.size:
            raise ValueError(f"Expected 1 or {g.size} plane spacings, got {spacing.size}")

        # Positions along the axis, unwrapped to the interval [g[0], g[0] + L)
        p = np.mod(np.asarray(atom_coord, dtype=float)[:, axis], L)
        p[p < g[0]] += L
        bounds = np.append(g, g[0] + L)

        eps = np.full(g.size, np.nan)
        for i in range(g.size):
            ps = np.sort(p[(p > bounds[i] + margin) & (p < bounds[i+1] - margin)])
            if ps.size < 2:
                continue
            planes = np.array([q.mean() for q in np.split(ps, np.flatnonzero(np.diff(ps) > 0.25*spacing[i]) + 1)])
            if planes.size >= min_planes:
                eps[i] = np.polyfit(np.arange(planes.size), planes, 1)[0] / spacing[i] - 1.0
        return eps

# =====================================================================================

    @staticmethod
    def _primitive_lattice_basis(struct: str, alat: float) -> np.ndarray:
        """
        Primitive lattice basis of a cubic Bravais lattice.

        Parameters
        ----------
        struct : {'FCC', 'BCC', 'SC'}
            Crystal structure.
        alat : float
            Lattice parameter.

        Returns
        -------
        ndarray of float, shape (3,3)
            Primitive lattice vectors (columns), in crystal coordinates.
        """
        match struct.upper():
            case 'FCC':
                P = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]) / 2
            case 'BCC':
                P = np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]) / 2
            case 'SC':
                P = np.eye(3)
            case _:
                raise ValueError(f'Unsupported crystal structure: {struct}')
        return P * alat

    @staticmethod
    def _integer_column_basis(G: List[List[int]]) -> Tuple[List[List[int]], List[List[int]]]:
        """
        Basis of the lattice spanned by the columns of an integer matrix.

        Unimodular integer column operations bring ``G`` (shape (r, m), rank r)
        to lower-triangular form ``G @ U = [H | 0]``. Exact integer arithmetic.

        Parameters
        ----------
        G : list of list of int
            Integer matrix, r rows and m >= r columns, of full row rank.

        Returns
        -------
        H : list of list of int
            The first r columns of ``G @ U`` (r x r), a basis of the column lattice of ``G``.
        U : list of list of int
            The unimodular transformation (m x m).
        """
        G = [[int(v) for v in row] for row in G]
        r, m = len(G), len(G[0])
        U = [[int(i == j) for j in range(m)] for i in range(m)]
        def col_op(i, j, x, y, u, v):
            # (col_i, col_j) <- (x*col_i + y*col_j, u*col_i + v*col_j), with x*v - y*u = 1
            for M in (G, U):
                for row in M:
                    ci, cj = row[i], row[j]
                    row[i], row[j] = x*ci + y*cj, u*ci + v*cj
        def egcd(a, b):
            x0, y0, x1, y1 = 1, 0, 0, 1
            while b:
                q, a, b = a // b, b, a % b
                x0, x1 = x1, x0 - q*x1
                y0, y1 = y1, y0 - q*y1
            return a, x0, y0
        for i in range(r):
            for j in range(i + 1, m):
                a, b = G[i][i], G[i][j]
                if b == 0:
                    continue
                g, x, y = egcd(a, b)
                if g < 0:
                    g, x, y = -g, -x, -y
                col_op(i, j, x, y, -(b // g), a // g)
            if G[i][i] == 0:
                raise ValueError("The integer matrix is not of full row rank")
            if G[i][i] < 0:
                for M in (G, U):
                    for row in M:
                        row[i] = -row[i]
        return [row[:r] for row in G], U

    @staticmethod
    def _rationalize(values: np.ndarray, tol: float, max_denominator: int) -> Tuple[List[Fraction], int]:
        """
        Rational approximations of floating-point values, with their common denominator.

        Raises
        ------
        ValueError
            If a value is not within ``tol`` of a fraction with denominator <= ``max_denominator``.
        """
        fracs = []
        for v in np.asarray(values, dtype=float).ravel():
            f = Fraction(float(v)).limit_denominator(max_denominator)
            if abs(float(f) - v) > tol * max(1.0, abs(v)):
                raise ValueError(f"Value {v!r} is not rational within the tolerance (denominator <= {max_denominator})")
            fracs.append(f)
        den = 1
        for f in fracs:
            den = den * f.denominator // np.gcd(den, f.denominator)
        return fracs, int(den)

    @staticmethod
    def _lll_reduce(B: np.ndarray, delta: float = 0.99) -> np.ndarray:
        """
        LLL reduction of a lattice basis (columns), by integer column operations.
        """
        B = np.array(B, dtype=float, copy=True)
        n = B.shape[1]
        def gram_schmidt(B):
            Bs = np.zeros_like(B); mu = np.zeros((n, n))
            for i in range(n):
                Bs[:, i] = B[:, i]
                for j in range(i):
                    mu[i, j] = B[:, i] @ Bs[:, j] / (Bs[:, j] @ Bs[:, j])
                    Bs[:, i] -= mu[i, j] * Bs[:, j]
            return Bs, mu
        Bs, mu = gram_schmidt(B)
        k = 1
        while k < n:
            for j in range(k - 1, -1, -1):
                q = round(mu[k, j])
                if q != 0:
                    B[:, k] -= q * B[:, j]
                    Bs, mu = gram_schmidt(B)
            if Bs[:, k] @ Bs[:, k] >= (delta - mu[k, k-1]**2) * (Bs[:, k-1] @ Bs[:, k-1]):
                k += 1
            else:
                B[:, [k-1, k]] = B[:, [k, k-1]]
                Bs, mu = gram_schmidt(B)
                k = max(k - 1, 1)
        return B

    def get_dsc_lattice(self, rot_a: np.ndarray, rot_b: np.ndarray, plane_normal: Optional[Union[str, List[float], np.ndarray]] = None,
                        struct: Optional[str] = None, alat: Optional[float] = None,
                        tol: float = 1.0e-9, max_denominator: int = 10000) -> Dict[str, Any]:
        """
        DSC lattice of a bicrystal, and its sublattices related to a grain boundary plane.

        The DSC (displacement shift complete) lattice is the lattice generated
        by the lattice vectors of both crystals. A rigid translation of one
        crystal relative to the other by a DSC vector leaves the dichromatic
        pattern (the union of the two lattices) unchanged, apart from a rigid
        translation of the whole pattern. Distinct relative translations of the
        crystals are therefore represented by translations within one DSC cell.

        Parameters
        ----------
        rot_a, rot_b : ndarray of float, shape (3,3)
            Orientations of the two crystals, using the same convention as the
            crystal rotations passed to `do_bicrystal()` (they map crystal to lab
            coordinates, r = rot @ c). The misorientation must be a CSL
            misorientation.
        plane_normal : {'x', 'y', 'z'} or array_like of float, shape (3,), optional
            Normal of a grain boundary plane, in the lab frame. If given, the
            in-plane DSC sublattices are also evaluated (see Returns). The plane
            must be a rational plane of the DSC lattice (as a CSL plane is).
        struct : {'FCC', 'BCC', 'SC'}, optional
            Crystal structure. Defaults to the crystal structure of the simulation.
        alat : float, optional
            Lattice parameter. Defaults to the lattice parameter of the simulation.
        tol : float, optional
            Tolerance for the identification of rational numbers.
        max_denominator : int, optional
            Largest denominator in the identification of rational numbers (this
            bounds the Sigma values that can be handled).

        Returns
        -------
        dict
            - 'basis' : ndarray, shape (3,3) - reduced (LLL) DSC basis vectors (columns), lab frame
            - 'volume' : float - volume of the DSC cell
            - 'sigma' : int - Sigma, the volume of a primitive cell of the crystals divided by the DSC cell volume

            If `plane_normal` is given, also:

            - 'plane_basis' : ndarray, shape (3,2) - reduced basis (columns) of the DSC vectors
              parallel to the plane
            - 'plane_area' : float - area of the corresponding in-plane cell
            - 'step_height' : float - smallest non-zero component of a DSC vector along the normal
              (equal to 'volume' / 'plane_area')
            - 'projected_basis' : ndarray, shape (3,2) - reduced basis of the projection of the DSC
              lattice onto the plane
            - 'projected_area' : float - area of the corresponding in-plane cell

        Raises
        ------
        ValueError
            If the misorientation is not a CSL misorientation, if the plane is not
            a rational plane of the DSC lattice, or if the input is invalid.

        Notes
        -----
        A DSC vector d can be written as d = a + b, with lattice vectors a and b of
        crystals a and b. Translating crystal b by d therefore gives the same pair
        of lattices as translating both crystals by a. In a bicrystal with grain
        boundary planes at fixed positions (as constructed by `do_bicrystal()`),
        the grain boundary planes are then displaced by -a relative to the
        lattices, and the normal component of a is in general not zero, also for
        DSC vectors parallel to the plane. Relative translations that differ by
        DSC vectors (or by vectors of the projected lattice) thus give identical
        bicrystals, up to a rigid translation, only if the grain boundary planes
        are moved accordingly. Where the grain boundary position along the normal
        is not otherwise sampled or relaxed, it is an additional degree of freedom.

        The lattice of crystal b is expressed in the primitive basis of crystal a,
        M = A^-1 B, which is rational for a CSL misorientation. With the common
        denominator N of M, the DSC lattice is (1/N) A Z^3 generated by the columns
        of N [I | M], whose basis is obtained by exact integer column operations.
        """
        alat   = self._alat if alat is None else alat
        struct = self._struct if struct is None else struct
        rot_a  = np.asarray(rot_a, dtype=float).reshape(3, 3)
        rot_b  = np.asarray(rot_b, dtype=float).reshape(3, 3)
        P      = self._primitive_lattice_basis(struct, alat)
        A, B   = rot_a @ P, rot_b @ P

        # Lattice b in the primitive basis of lattice a (rational for a CSL misorientation)
        try:
            fracs, N = self._rationalize(np.linalg.solve(A, B), tol, max_denominator)
        except ValueError:
            raise ValueError("The crystal orientations are not related by a CSL misorientation (within the tolerance)")
        M_int = [[int(f * N) for f in fracs[3*i:3*i+3]] for i in range(3)]
        G     = [[N * int(i == j) for j in range(3)] + M_int[i] for i in range(3)]
        H, _  = self._integer_column_basis(G)
        D     = A @ (np.array(H, dtype=float) / N)
        D     = self._lll_reduce(D)
        if np.linalg.det(D) < 0:
            D[:, 2] = -D[:, 2]
        volume = abs(np.linalg.det(D))
        sigma  = int(round(abs(np.linalg.det(A)) / volume))
        out = {'basis': D, 'volume': volume, 'sigma': sigma}

        if plane_normal is not None:
            if isinstance(plane_normal, str):
                axes = {'x': 0, 'y': 1, 'z': 2}
                if plane_normal.lower() not in axes:
                    raise ValueError(f"plane_normal must be 'x', 'y', 'z' or a vector, got '{plane_normal}'")
                n = np.eye(3)[axes[plane_normal.lower()]]
            else:
                n = np.asarray(plane_normal, dtype=float).reshape(3)
                n = n / np.linalg.norm(n)
            # Normal components of the DSC basis vectors, proportional to an integer vector q
            w   = D.T @ n
            imx = int(np.argmax(np.abs(w)))
            try:
                fr, den = self._rationalize(w / w[imx], tol, max_denominator)
            except ValueError:
                raise ValueError(f"The plane with normal {n} is not a rational plane of the DSC lattice")
            q = [int(f * den) for f in fr]
            # Unimodular U with q @ U = [g, 0, 0]: columns 2 and 3 span the DSC vectors parallel to the plane
            _, U = self._integer_column_basis([q])
            U = np.array(U, dtype=float)
            Bp = self._lll_reduce(D @ U[:, 1:3])
            plane_area  = np.linalg.norm(np.cross(Bp[:, 0], Bp[:, 1]))
            out.update(plane_basis=Bp, plane_area=plane_area, step_height=volume / plane_area)
            # Projection of the DSC lattice onto the plane: generated by Bp and the projection of D @ U[:, 0]
            v  = D @ U[:, 0]
            v  = v - (v @ n) * n
            c  = np.linalg.lstsq(Bp, v, rcond=None)[0]
            try:
                fc, dc = self._rationalize(c, tol, max_denominator)
            except ValueError:
                raise ValueError("The projection of the DSC lattice onto the plane is not a lattice (within the tolerance)")
            Hp, _ = self._integer_column_basis([[dc, 0, int(fc[0] * dc)], [0, dc, int(fc[1] * dc)]])
            Bq = self._lll_reduce(Bp @ (np.array(Hp, dtype=float) / dc))
            out.update(projected_basis=Bq, projected_area=np.linalg.norm(np.cross(Bq[:, 0], Bq[:, 1])))
        return out

# =====================================================================================
