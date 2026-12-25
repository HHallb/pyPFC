# Copyright (C) 2026 Håkan Hallberg
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE file for full license text

import numpy as np
import torch
import time
import os
from pypfc_io import setup_io
from typing import Union, List, Optional, Tuple, Dict, Any, Literal, Callable, overload
class setup_simulation(setup_io):
    """
    This is the primary class for conducting PFC simulations, providing complete
    functionality for time evolution, energy evaluation, and phase field analysis.
    It combines all inherited capabilities from the class hierarchy:
    
    - Grid setup and domain discretization (pypfc_grid)
    - Mathematical operations and device management (pypfc_base)  
    - Density field generation and crystal structures (pypfc_pre)
    - File I/O operations and data export (pypfc_io)
    
    The class uses a configuration-driven approach where all simulation parameters
    are managed through a DEFAULTS dictionary. User configurations merge with defaults,
    to provide parameter handling with fallback values.
        
    Notes
    -----
    All grid divisions (ndiv) must be even numbers for FFT compatibility.
    The class automatically validates configuration parameters and provides
    informative error messages for invalid inputs.
    """

    DEFAULTS = {
        'dtime':                    1.0e-4,
        'struct':                   'FCC',
        'alat':                     1.0,
        'sigma':                    0.0,
        'npeaks':                   2,
        'alpha':                    [1, 1, 1],
        'C20_amplitude':            0.0,
        'C20_alpha':                1.0,
        'pf_gauss_var':             1.0,
        'normalize_pf':             True,
        'update_scheme':            '1st_order',
        'update_scheme_params':     [1.0, 1.0, 1.0, None, None, None],
        'mobility_m0':              0.0,
        'device_type':              'gpu',
        'device_number':            0,
        'dtype_cpu':                np.double,
        'dtype_gpu':                torch.float64,
        'verbose':                  False,
        'evaluate_phase_field':     False,
        'density_interp_order':     2,
        'density_threshold':        0.0,
        'density_merge_distance':   0.1,
        'pf_iso_level':             0.5,
        'torch_threads':            os.cpu_count(),
        'torch_threads_interop':    os.cpu_count(),
    }

    def __init__(self, domain_size: Union[List[float], np.ndarray], ndiv: Optional[Union[List[int], np.ndarray]] = None, config: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        """Initialize PFC simulation with domain parameters and configuration.
        
        Sets up the complete simulation environment including grid discretization,
        device configuration, and all numerical parameters needed for PFC evolution.
        
        Parameters
        ----------
        domain_size : array_like of float, shape (3,)
            Physical size of simulation domain [Lx, Ly, Lz] in lattice parameter units.
            This defines the spatial extent of the simulation box.
        ndiv : array_like of int, shape (3,), optional
            Number of grid divisions [nx, ny, nz]. All values must be even numbers
            for FFT compatibility. If not provided, automatically calculated as
            `domain_size / alat * 8` (8 points per lattice spacing).
        config : dict, optional
            Configuration parameters as key-value pairs.
            See the [pyPFC overview](core.md) for a complete list of the configuration parameters.
        **kwargs : dict, optional
            Individual configuration parameters passed as keyword arguments.
            These will override any corresponding values in the config dictionary.
            
        Raises
        ------
        ValueError
            If any element in `ndiv` is not an even number.
            
        Examples
        --------
        >>> # Basic simulation setup
        >>> sim = setup_simulation([10.0, 10.0, 10.0])
        
        >>> # Custom grid and parameters using config dictionary
        >>> config = {'dtime': 5e-5, 'struct': 'BCC', 'verbose': True}
        >>> sim = setup_simulation([8.0, 8.0, 8.0], ndiv=[64, 64, 64], config=config)
        
        >>> # Using individual keyword arguments
        >>> sim = setup_simulation([8.0, 8.0, 8.0], pf_iso_level=0.5, dtime=1e-4, verbose=True)
        
        >>> # Mixing config dictionary and keyword arguments (kwargs take precedence)
        >>> sim = setup_simulation([8.0, 8.0, 8.0], config=config, pf_iso_level=0.3)
        """

        # Merge user parameters with defaults, but only use keys present in DEFAULTS
        # ==========================================================================
        cfg = dict(self.DEFAULTS)
        ignored = set()
        
        # First apply config dictionary if provided
        if config is not None:
            filtered_config = {k: v for k, v in config.items() if k in self.DEFAULTS}
            cfg.update(filtered_config)
            ignored.update(set(config.keys()) - set(self.DEFAULTS.keys()))
        
        # Then apply individual keyword arguments (these take precedence over config)
        if kwargs:
            filtered_kwargs = {k: v for k, v in kwargs.items() if k in self.DEFAULTS}
            cfg.update(filtered_kwargs)
            ignored.update(set(kwargs.keys()) - set(self.DEFAULTS.keys()))
        if ignored:
            print(f"Ignored config keys: {ignored}")

        # Ensure domain_size is a numpy array
        # ===================================
        domain_size = np.array(domain_size, dtype=cfg['dtype_cpu'])

        # Ensure ndiv is a numpy array
        # ============================
        if ndiv is not None:
            ndiv = np.array(ndiv, dtype=int)
        else:
            ndiv = np.array(domain_size) / cfg['alat'] * 8 # Default to 8 points per lattice spacing
            ndiv = ndiv.astype(int)

        # Check that all ndiv values are even
        # ===================================
        if not np.all(ndiv % 2 == 0):
            raise ValueError(f"All values in ndiv must be even, but got ndiv={ndiv}")
            
        # Initiate the inherited class
        # ============================
        super().__init__(domain_size, ndiv, config=cfg)

        # Handle input arguments
        # ======================
        self._dtime                = cfg['dtime']
        self._update_scheme        = cfg['update_scheme']
        self._update_scheme_params = cfg['update_scheme_params']
        self._alat                 = cfg['alat']
        self._alpha                = cfg['alpha']
        self._pf_gauss_var         = cfg['pf_gauss_var']
        self._normalize_pf         = cfg['normalize_pf']
        self._evaluate_phase_field = cfg['evaluate_phase_field']
        self._C20_amplitude        = cfg['C20_amplitude']
        self._C20_alpha            = cfg['C20_alpha']
        self._mobility_m0          = self._check_mobility_m0(cfg['mobility_m0'])

        # Initiate additional class variables
        # ===================================
        self._using_setup_file = False
        self._setup_file_path  = None
        self._use_H2           = False
        self._H2_params        = None   # (H0, Rot) of the directional correlation kernel, set by set_H2()
        self._pf_kernel_params = None   # (H0, Rot) of the phase field kernel, set by set_phase_field_kernel()
        self._C2_is_custom     = False  # True if C2 has been set by set_C2_d()

        # Allocate torch tensors and ensure that they are contiguous in memory
        # ====================================================================
        if self._verbose: tstart = time.time()
        self._tmp_d    = torch.zeros((self._nx, self._ny, self._nz),      dtype=self._dtype_gpu, device=self._device)
        self._den_d    = torch.zeros((self._nx, self._ny, self._nz),      dtype=self._dtype_gpu, device=self._device)
        self._f_tmp_d  = torch.zeros((self._nx, self._ny, self._nz_half), dtype=self._ctype_gpu, device=self._device)
        self._f_den_d  = torch.zeros((self._nx, self._ny, self._nz_half), dtype=self._ctype_gpu, device=self._device)
        self._f_den2_d = torch.zeros((self._nx, self._ny, self._nz_half), dtype=self._ctype_gpu, device=self._device)
        self._f_den3_d = torch.zeros((self._nx, self._ny, self._nz_half), dtype=self._ctype_gpu, device=self._device)

        self._tmp_d    = self._tmp_d.contiguous()
        self._den_d    = self._den_d.contiguous()
        self._f_tmp_d  = self._f_tmp_d.contiguous()
        self._f_den_d  = self._f_den_d.contiguous()
        self._f_den2_d = self._f_den2_d.contiguous()
        self._f_den3_d = self._f_den3_d.contiguous()

        # Density at the previous time step, allocated and initialized by _build_update_scheme() for the '2nd_order' scheme
        self._f_denOld_d = None

        if self._verbose:
            tend = time.time()
            print(f'Time to allocate tensors: {tend-tstart:.3f} s')

        # Get two-point pair correlation function
        # =======================================
        if self._verbose: tstart = time.time()
        self._C2_d = self.evaluate_C2_d()
        if self._verbose:
            tend = time.time()
            print(f'Time to construct C2_d: {tend-tstart:.3f} s')

        # Set phase field kernels, if needed
        # ==================================
        if self._evaluate_phase_field:
            self.set_phase_field_kernel()
            self.set_phase_field_smoothing_kernel(pf_gauss_var=self._pf_gauss_var)

        # Define scheme for PFC density field time integration
        # ====================================================
        if self._verbose: tstart = time.time()
        self.update_density = self._build_update_scheme()
        if self._verbose:
            tend = time.time()
            print(f'Time to construct the time integration scheme ({self._update_scheme}): {tend-tstart:.3f} s')

# =====================================================================================

    def set_alat(self, alat: float) -> None:
        """
        Set the lattice parameter.
        
        Parameters
        ----------
        alat : float
            Lattice parameter.
        """
        self._alat = alat

# =====================================================================================

    def get_alat(self) -> float:
        """
        Get the current lattice parameter.
        
        Returns
        -------
        float
            Current lattice parameter value.
        """
        return self._alat

# =====================================================================================

    def set_dtime(self, dtime: float) -> None:
        """
        Set the time step.

        The precomputed operators of the time integration scheme are updated
        for the new time step. For the '2nd_order' scheme, the density at the
        previous time step is also re-evaluated for the new time step (by a
        second-order Taylor expansion, using the current density, its rate and
        its second time derivative), so that the integration continues without
        loss of accuracy.

        Parameters
        ----------
        dtime : float
            Time step size. Must be positive and small enough for stability.
        """
        dtime_old   = self._dtime
        self._dtime = dtime
        if self._update_scheme == '2nd_order' and self._f_denOld_d is not None and dtime != dtime_old:
            self._set_previous_density(dtime_old=dtime_old)
        self.update_density = self._build_update_scheme()

# =====================================================================================

    def get_dtime(self) -> float:
        """
        Get the current time step size.
        
        Returns
        -------
        float
            Current time step size for integration.
        """
        return self._dtime

# =====================================================================================

    def set_alpha(self, alpha: Union[List[float], np.ndarray]) -> None:
        """
        Set the alpha parameters, controlling the widths of the
        Gaussian peaks of the pair correlation function.
        
        Parameters
        ----------
        alpha : float
            Pair correlation peak widths.
        """
        self._alpha = alpha

# =====================================================================================

    def get_alpha(self) -> np.ndarray:
        """
        Get the current alpha parameters.
        
        Returns
        -------
        float
            Current alpha parameter values.
        """
        return self._alpha

# =====================================================================================

    def set_C2_d(self, C2_d: torch.Tensor) -> None:
        """
        Set the two-point correlation function in Fourier space.
        
        Parameters
        ----------
        C2_d : torch.Tensor
            Two-point correlation function tensor in Fourier space.
            Must match the grid dimensions and be on the correct device.

        Notes
        -----
        The precomputed operators of the time integration scheme are updated
        to use the new correlation function.
        """
        self._C2_d          = C2_d
        self._C2_is_custom  = True
        self.update_density = self._build_update_scheme()

# =====================================================================================

    def set_domain_size(self, domain_size: Union[List[float], np.ndarray]) -> None:
        """
        Change the physical size of the simulation domain, keeping the grid.

        The number of grid points (`ndiv`) is kept and the grid spacing changes
        accordingly. The density values at the grid points are kept, i.e. the
        density field is affinely stretched (or compressed) together with the
        domain, and the mean density is unchanged. All quantities that depend on
        the grid spacing are re-evaluated: the wave vectors, the pair correlation
        function C2, the directional correlation kernel H2 (if set), the phase
        field kernels (if set) and the operators of the time integration scheme.

        A typical use is to relax the domain size to zero stress in one or more
        directions, e.g. normal to the grain boundaries of a periodic bicrystal,
        where a change of the number of lattice planes otherwise leaves the
        grains uniformly strained: if the grains are strained by `eps` along x,
        `set_domain_size([Lx/(1+eps), Ly, Lz])` removes the strain.

        Parameters
        ----------
        domain_size : array_like of float, shape (3,)
            New domain size [Lx, Ly, Lz], in units of the lattice parameter.

        Raises
        ------
        ValueError
            If `domain_size` does not contain three positive, finite values.

        Notes
        -----
        For the '2nd_order' scheme, the time integration restarts from rest
        (zero time derivative of the density). A correlation function set by
        `set_C2_d()` refers to the previous grid spacing and is replaced by the
        one evaluated from the model parameters (a warning is issued). Rescaling
        the domain by more than a small strain (a few percent) changes the
        lattice spacing far from equilibrium and is not recommended.
        """
        domain_size = np.array(domain_size, dtype=self._dtype_cpu, copy=True).reshape(-1)
        if domain_size.size != 3 or not np.all(np.isfinite(domain_size)) or np.any(domain_size <= 0):
            raise ValueError(f"domain_size must contain three positive, finite values, got {domain_size}")
        domain_size_old = np.array(self._domain_size, dtype=self._dtype_cpu)

        # Grid
        self._domain_size = domain_size
        self._ddiv        = domain_size / np.asarray(self._ndiv)
        self._dx, self._dy, self._dz = self._ddiv

        # Wave vectors and correlation functions
        self._k2_d = self.evaluate_k2_d()
        if self._C2_is_custom:
            import warnings
            warnings.warn("set_domain_size(): the correlation function set by set_C2_d() is replaced by the one "
                          "evaluated from the model parameters for the new grid spacing.")
            self._C2_is_custom = False
        self._C2_d = self.evaluate_C2_d()
        if self._use_H2:
            self._f_H_d = self.evaluate_directional_correlation_kernel(*self._H2_params).contiguous()

        # Phase field kernels
        if self._pf_kernel_params is not None:
            self.set_phase_field_kernel(*self._pf_kernel_params)
        if hasattr(self, '_f_pf_smoothing_kernel_d'):
            self.set_phase_field_smoothing_kernel()

        # Time integration scheme ('2nd_order': restart from rest)
        if self._f_denOld_d is not None:
            self._f_denOld_d = None
        self.update_density = self._build_update_scheme()

        # Log the change in the setup file, if active
        if self._using_setup_file:
            self.append_to_info_file(f'Domain size changed from {domain_size_old} to {domain_size} (grid spacing {self._ddiv})',
                                     output_path=self._setup_file_path)

# =====================================================================================

    def get_C2_d(self) -> torch.Tensor:
        """
        Get the current two-point correlation function.
        
        Returns
        -------
        torch.Tensor
            Two-point correlation function in Fourier space.
        """
        return self._C2_d

# =====================================================================================

    def set_H2(self, H0: float, Rot: np.ndarray) -> None:
        """
        Set the directional correlation kernel for extended PFC models.
        
        Configures the H2 kernel used in extended phase field crystal
        models to introduce directional correlations.
        
        Parameters
        ----------
        H0 : float
            Amplitude of the directional correlation kernel.
        Rot : array_like or None
            Rotation matrix for orienting the kernel. If None,
            uses identity orientation.
        """
        self._f_H_d     = self.evaluate_directional_correlation_kernel(H0, Rot)
        self._f_H_d     = self._f_H_d.contiguous()
        self._use_H2    = True
        self._H2_params = (H0, Rot)
        self.update_density = self._build_update_scheme()  # Recompute the update scheme to include H2

# =====================================================================================

    def set_update_scheme(self, update_scheme: str) -> None:
        """
        Set the time integration scheme for density evolution.
        
        Parameters
        ----------
        update_scheme : str
            Time integration method. Options: '1st_order', '2nd_order',
            'exponential'.

        Notes
        -----
        When switching to the '2nd_order' scheme from another scheme, the
        integration starts from rest (zero time derivative of the density).
        """
        if update_scheme not in ('1st_order', '2nd_order', 'exponential'):
            raise ValueError(f"Unknown update_scheme: {update_scheme}")
        if update_scheme != '2nd_order' or self._update_scheme != '2nd_order':
            self._f_denOld_d = None  # Re-initialized by _build_update_scheme(), if needed
        self._update_scheme = update_scheme
        self.update_density = self._build_update_scheme()

# =====================================================================================

    def get_update_scheme(self) -> str:
        """
        Get the current time integration scheme.

        Returns
        -------
        update_scheme : str
            Time integration method: '1st_order', '2nd_order' or 'exponential'.
        """
        return self._update_scheme

# =====================================================================================

    def set_update_scheme_params(self, params: Union[List[float], np.ndarray]) -> None:
        """
        Set parameters for the time integration scheme.
        
        Parameters
        ----------
        params : array_like
            Parameters specific to the chosen integration scheme.
            Format depends on the selected scheme type.
        """
        self._update_scheme_params = params
        self.update_density = self._build_update_scheme()  

# =====================================================================================

    def get_update_scheme_params(self) -> np.ndarray:
        """
        Get the current integration scheme parameters.
        
        Returns
        -------
        array_like
            Current parameters for the time integration scheme.
        """
        return self._update_scheme_params

# =====================================================================================

    @staticmethod
    def _check_mobility_m0(m0: float) -> float:
        """
        Validate the mobility parameter m0.

        Parameters
        ----------
        m0 : float
            Mobility parameter, see `set_mobility_m0()`.

        Returns
        -------
        float
            The validated value.

        Raises
        ------
        ValueError
            If m0 is not a finite, non-negative number.
        """
        try:
            m0 = float(m0)
        except (TypeError, ValueError):
            raise ValueError(f"mobility_m0 must be a finite, non-negative number, got {m0!r}")
        if not np.isfinite(m0) or m0 < 0:
            raise ValueError(f"mobility_m0 must be a finite, non-negative number, got {m0}")
        return m0

# =====================================================================================

    def set_mobility_m0(self, m0: float) -> None:
        """
        Set the mobility parameter m0 of the time integration.

        The evolution equations use the mobility operator M(k) = k^2 + m0 in
        Fourier space, for all wave vectors k != 0, and M(0) = 0. With m0 = 0
        (default), M(k) = k^2, i.e. the conserved PFC dynamics dn/dt = lap(mu).
        With m0 > 0, density modulations with long wavelengths, which relax
        slowly (at a rate proportional to k^2) under the conserved dynamics,
        relax at a rate set by m0 instead. The mean density is still conserved
        exactly, and the stationary states (uniform chemical potential) are
        the same as for m0 = 0. The dynamics is, however, not the physical PFC
        dynamics for m0 > 0, so the option is intended for the equilibration of
        states, e.g. of grain boundaries, whose time evolution is not of interest.

        Parameters
        ----------
        m0 : float
            Non-negative mobility parameter.

        Raises
        ------
        ValueError
            If m0 is not a finite, non-negative number.
        """
        self._mobility_m0 = self._check_mobility_m0(m0)
        self._simulation_config['mobility_m0'] = self._mobility_m0
        self.update_density = self._build_update_scheme()

# =====================================================================================

    def get_mobility_m0(self) -> float:
        """
        Get the mobility parameter m0 of the time integration.

        Returns
        -------
        float
            Mobility parameter m0, see `set_mobility_m0()`.
        """
        return self._mobility_m0

# =====================================================================================

    def _get_mobility_d(self) -> torch.Tensor:
        """
        Mobility operator of the time integration in Fourier space.

        Returns
        -------
        mob_d : torch.Tensor
            M(k) = k^2 + m0 for k != 0 and M(0) = 0, with shape (nx, ny, nz//2+1).
            For m0 = 0, this is the wave vector tensor k^2 itself (no copy).
        """
        if self._mobility_m0 == 0.0:
            return self._k2_d
        mob_d = self._k2_d + self._mobility_m0
        mob_d[0, 0, 0] = 0.0
        return mob_d.contiguous()

# =====================================================================================

    def get_energy(self, include_total: bool = False) -> Union[Tuple[np.ndarray, float], Tuple[np.ndarray, float, float]]:
        """
        Get the PFC energy density and its mean value, optionally including total energy.
        
        Computes the local energy density field and its spatial average using
        the current density field configuration.

        Parameters
        ----------
        include_total : bool, optional
            If True, include the integrated total energy as a third return
            value. Defaults to False for compatibility with legacy callers.
        
        Returns
        -------
        ene : ndarray of float, shape (nx,ny,nz)
            Local energy density field on CPU.
        ene_av : float
            Spatially averaged energy density.
        ene_tot : float, optional
            Integrated total energy, returned only when ``include_total=True``.
        """
        return self.evaluate_energy(include_total=include_total)

# =====================================================================================

    def get_chemical_potential(self) -> Tuple[np.ndarray, float]:
        """
        Get the PFC chemical potential field and its mean value.
        
        Computes the local chemical potential field and its spatial average using
        the current density field configuration.
        
        Returns
        -------
        chem_pot : ndarray of float, shape (nx,ny,nz)
            Local chemical potential field on CPU.
        chem_pot_av : float
            Spatially averaged chemical potential.
        """
        return self.evaluate_chemical_potential()

# =====================================================================================

    def get_grand_potential_energy(self) -> Tuple[np.ndarray, float]:
        """
        Get the grand potential energy density field and its mean value.
        
        Computes the grand potential energy density field and its spatial average.
        
        Returns
        -------
        grand_potential_energy : ndarray of float, shape (nx,ny,nz)
            Local grand potential energy density field on CPU.
        grand_potential_energy_av : float
            Spatially averaged grand potential energy density.
        """
        return self.evaluate_grand_potential_energy()

# =====================================================================================

    def get_density(self) -> np.ndarray:
        """
        Get the PFC density field and its mean value.
        
        Returns the current density field and its spatial average, transferring
        data from GPU to CPU if necessary.
        
        Returns
        -------
        den : ndarray of float, shape (nx,ny,nz)
            Density field on CPU. This is a copy, which is not affected by
            subsequent time steps (also when running on the CPU device).
        den_av : float
            Spatially averaged density.
        """
        den    = self._den_d.detach().to('cpu', copy=True).numpy()
        den_av = torch.mean(self._den_d).detach().cpu().numpy()
        return den, den_av

# =====================================================================================

    def set_density(self, density: np.ndarray) -> None:
        """
        Set the PFC density field.
        
        Updates the density field and automatically computes its Fourier transform
        for subsequent calculations.

        Parameters
        ----------
        density : ndarray of float, shape (nx,ny,nz)
            New density field configuration. The array is copied (and converted
            to the floating-point precision of the simulation), i.e. it is not
            modified by subsequent time steps (also when running on the CPU device).

        Notes
        -----
        For the '2nd_order' update scheme, the time integration (re)starts from
        rest (zero time derivative of the density field), see
        `_set_previous_density()`.
        """
        self._den_d   = torch.from_numpy(np.ascontiguousarray(density)).to(device=self._device, dtype=self._dtype_gpu, copy=True)
        self._f_den_d = torch.fft.rfftn(self._den_d).to(self._f_den_d.dtype)
        if self._f_denOld_d is not None:
            self._set_previous_density()

# =====================================================================================

    def set_phase_field_kernel(self, H0: float = 1.0, Rot: Optional[Union[np.ndarray, List[np.ndarray]]] = None) -> None:
        """
        Set phase field kernel for directional analysis.
        
        Configures the correlation kernel used for phase field evaluation,
        allowing for directional filtering or isotropic analysis.
        
        Parameters
        ----------
        H0 : float, optional
            Kernel amplitude.
        Rot : ndarray of float, shape (3,3), optional
            Rotation matrix for directional kernel. If `None`, uses isotropic
            two-point correlation function.
        """
        if Rot is None:
            self._f_pf_kernel_d = self._C2_d
            self._f_pf_kernel_d = self._f_pf_kernel_d.contiguous()
        else:
            self._f_pf_kernel_d = self.evaluate_directional_correlation_kernel(H0, Rot)
            self._f_pf_kernel_d = self._f_pf_kernel_d.contiguous()
        self._pf_kernel_params = (H0, Rot)

# =====================================================================================

    def set_phase_field_smoothing_kernel(self, pf_gauss_var: Optional[float] = None) -> None:
        """
        Set phase field smoothing kernel.
        
        Configures Gaussian smoothing parameters for phase field calculations.
        
        Parameters
        ----------
        pf_gauss_var : float, optional
            Gaussian variance for smoothing kernel. If `None`, uses current value.
        """
        if pf_gauss_var is not None:
            self._pf_gauss_var = pf_gauss_var
        denom1 = 2 * self._pf_gauss_var**2
        denom2 = self._pf_gauss_var * torch.sqrt(torch.tensor(2.0, device=self._device, dtype=self._dtype_gpu))
        self._f_pf_smoothing_kernel_d = torch.exp(-self._k2_d / denom1) / denom2
        self._f_pf_smoothing_kernel_d = self._f_pf_smoothing_kernel_d.contiguous()

# =====================================================================================

    def cleanup(self) -> None:
        """
        Clean up allocated tensors and free device memory.
        
        Explicitly deletes PyTorch tensors to free GPU/CPU memory. This is
        particularly important for GPU simulations to prevent memory leaks
        and ensure proper resource management.
        
        Notes
        -----
        This method should be called at the end of simulations, especially
        when running multiple simulations sequentially or when GPU memory
        is limited. The method automatically detects which tensors exist
        based on the update scheme and cleans up accordingly.
        """
        del self._tmp_d, self._C2_d, self._f_den_d, self._f_den2_d, self._f_den3_d
        del self._den_d, self._f_tmp_d, self._k2_d, self._mob_d
        del self._ampl_d, self._nlns_d

        if self._update_scheme=='1st_order':
            del self._f_Lterm_d

        if self._update_scheme=='2nd_order':
            del self._f_denOld_d
            del self._f_Lterm0_d
            del self._f_Lterm1_d
            del self._f_Lterm2_d
            del self._f_Lterm3_d

        if self._update_scheme=='exponential':
            del self._f_Lterm0_d
            del self._f_Lterm1_d

        if self._evaluate_phase_field:
            del self._f_pf_kernel_d, self._f_pf_smoothing_kernel_d

        if self._use_H2:
            del self._f_H_d

        torch.cuda.empty_cache()  # Frees up unused GPU memory

        # Write finishing time stamp to the setup file, if it is active
        # =============================================================
        if self._using_setup_file:
            self.append_to_info_file(f' ', output_path=self._setup_file_path)
            self.append_to_info_file(f'======================================================', output_path=self._setup_file_path)
            self.append_to_info_file(f'{self.get_time_stamp()}', output_path=self._setup_file_path)
            self.append_to_info_file(f'======================================================', output_path=self._setup_file_path)

# =====================================================================================

    def _build_update_scheme(self) -> Callable[..., torch.Tensor]:
        """
        Establish the PFC time integration scheme and return method handle.
        
        Configures the selected time integration scheme and returns a function
        handle to the appropriate update method. This method sets up scheme-specific
        parameters and precomputed terms for efficient time stepping. It is a
        private method, called by the constructor and by the methods that change
        the scheme, its parameters, the time step or the correlation kernel. Use
        `get_update_scheme()` to get the name of the current scheme.

        Returns
        -------
        update_density : callable
            Function handle to the selected time integration method.
            
        Raises
        ------
        ValueError
            If alpha, beta, gamma parameters are not provided for '2nd_order' scheme,
            or if gamma is not positive.
        ValueError
            If the specified update_scheme is not supported.

        Notes
        -----
        The method automatically precomputes linear terms in Fourier space
        to optimize performance during time stepping. Different schemes require
        different numbers of precomputed terms and have varying stability
        properties and computational costs. The precomputed terms depend on the
        time step and are updated by `set_dtime()`.

        With the linear operator L = g1 - C2 (- H2) and the nonlinear terms
        N = -g2*n^2/2 + g3*n^3/3, the chemical potential in Fourier space is
        mu = L*n + N and the schemes are:

        - '1st_order': dn/dt = lap(mu), semi-implicit Euler (L implicit, N explicit).
        - '2nd_order': gamma*d2n/dt2 + beta*dn/dt = alpha^2*lap(mu), second-order
          accurate three-level scheme (see `_update_density_2()`).
        - 'exponential': dn/dt = lap(mu), exponential time differencing (L exact,
          N constant over the time step).

        In Fourier space, lap(mu) is evaluated as -M*mu, with the mobility operator
        M = k^2 (+ m0 for k != 0), see `set_mobility_m0()`. In the documentation of
        the update functions, k^2 stands for M.
        """

        # Scheme parameters
        # =================
        if len(self._update_scheme_params) != 6:
            raise ValueError("update_scheme_params must contain six entries: [g1, g2, g3, alpha, beta, gamma].")
        g1, _, _, alpha, beta, gamma = self._update_scheme_params
        dt = self._dtime

        if self._use_H2 and self._verbose:
            print("Using an orientation-dependent kernel H2 in the time integration scheme.")

        # Mobility operator, M(k) = k^2 (+ m0 for k != 0)
        # ===============================================
        self._mob_d = self._get_mobility_d()

        # Pre-compute contants and define the update function
        # ===================================================
        if self._update_scheme == '1st_order':
            # (n^(n) - dt*M*N^(n)) * f_Lterm_d = n^(n+1)
            self._f_Lterm_d = (1.0 / (1.0 + dt * self._mob_d * self._get_linear_operator_d())).contiguous()
            self.update_density = self._update_density_1
        elif self._update_scheme == '2nd_order':
            if any(p is None for p in self._update_scheme_params[3:]):
                raise ValueError("alpha, beta, gamma parameters must be provided for the '2nd_order' update_scheme.")
            if not gamma > 0:
                raise ValueError("gamma must be positive for the '2nd_order' update_scheme (use '1st_order' for gamma = 0).")
            L_d = self._get_linear_operator_d()
            self._f_Lterm0_d = float(4 * gamma)
            self._f_Lterm1_d = float(2 * (dt ** 2) * (alpha ** 2))
            self._f_Lterm2_d = (2 * (dt ** 2) * (alpha ** 2) * self._mob_d * L_d).contiguous()
            self._f_Lterm3_d = (2 * gamma + beta * dt + (dt ** 2) * (alpha ** 2) * self._mob_d * L_d).contiguous()
            if self._f_denOld_d is None:
                # Density at the previous time step, needed by the three-level scheme (start from rest)
                self._f_denOld_d = torch.empty_like(self._f_den_d).contiguous()
                self._set_previous_density()
            self.update_density = self._update_density_2
        elif self._update_scheme == 'exponential':
            # n^(n+1) = f_Lterm1_d * n^(n) + f_Lterm0_d * N^(n), with
            # f_Lterm1_d = exp(-M*L*dt) and f_Lterm0_d = (exp(-M*L*dt) - 1)/L (limit -M*dt for L = 0)
            L_d      = self._get_linear_operator_d()
            L_safe_d = torch.where(L_d == 0, torch.ones_like(L_d), L_d)
            self._f_Lterm1_d = torch.exp(-self._mob_d * L_d * dt).contiguous()
            self._f_Lterm0_d = torch.where(L_d == 0, -self._mob_d * dt,
                                           torch.expm1(-self._mob_d * L_d * dt) / L_safe_d).contiguous()
            self.update_density = self._update_density_exp
        else:
            raise ValueError(f"Unknown update_scheme: {self._update_scheme}")

        return self.update_density

# =====================================================================================

    def _get_linear_operator_d(self) -> torch.Tensor:
        """
        Linear part of the chemical potential in Fourier space.

        Returns
        -------
        L_d : torch.Tensor
            The operator g1 - C2 (- H2, if a directional correlation kernel is set),
            with shape (nx, ny, nz//2+1).
        """
        L_d = self._update_scheme_params[0] - self._C2_d
        if self._use_H2:
            L_d = L_d - self._f_H_d
        return L_d

# =====================================================================================

    def _set_previous_density(self, dtime_old: Optional[float] = None) -> None:
        """
        Evaluate the density at the previous time step for the '2nd_order' scheme.

        Start from rest (`dtime_old=None`): zero rate of the density, expressed by
        central differences, means n^(-1) = n^(1). Inserted in the time integration
        scheme, this gives

            n^(-1) = n^(1) = n^(0) - dt^2*alpha^2*k^2*mu^(0) / (2*gamma + dt^2*alpha^2*k^2*max(L,0))

        which equals the second-order Taylor expansion n^(0) + dt^2/2*d2n/dt2 (with
        gamma*d2n/dt2 = alpha^2*lap(mu)) for modes resolved by the time step, while
        modes that oscillate too fast to be resolved (omega*dt > 1) remain bounded.

        Change of time step (`dtime_old` given): the rate and the second time
        derivative of the density are estimated from the current density, the
        density at the previous time step (at t - dtime_old) and the evolution
        equation gamma*d2n/dt2 + beta*dn/dt = alpha^2*lap(mu), with the same
        regularization of unresolved modes, after which the density at t - dt is
        obtained by a second-order Taylor expansion for the current time step
        dt = `self._dtime`.

        Both cases retain the second-order accuracy of the time integration.

        Parameters
        ----------
        dtime_old : float, optional
            If `None` (default), the integration (re)starts from rest. Otherwise,
            `self._f_denOld_d` is assumed to hold the density at t - dtime_old.

        Notes
        -----
        This is a private method used internally by `set_density()`,
        `set_dtime()` and `_build_update_scheme()`.
        """
        _, g2, g3, alpha, beta, gamma = self._update_scheme_params
        dt = self._dtime

        # Chemical potential in Fourier space, at the current density
        torch.fft.rfftn(self._den_d.pow(2), out=self._f_den2_d)
        torch.fft.rfftn(self._den_d.pow(3), out=self._f_den3_d)
        L_d    = self._get_linear_operator_d()
        f_mu_d = L_d * self._f_den_d - (g2 / 2) * self._f_den2_d + (g3 / 3) * self._f_den3_d

        # alpha^2*M and the positive part of L (implicit regularization of unresolved modes)
        x_d    = (alpha ** 2) * self._mob_d
        Lpos_d = torch.clamp(L_d, min=0.0)

        if dtime_old is None:
            # Start from rest: n^(-1) = n^(1)
            self._f_denOld_d.copy_(self._f_den_d - ((dt ** 2) * x_d / (2 * gamma + (dt ** 2) * x_d * Lpos_d)) * f_mu_d)
        else:
            # n(t-dt_old) = n - dt_old*v + dt_old^2/2*a, gamma*a + beta*v = -alpha^2*k^2*mu (regularized)
            dt_r    = max(dt, dtime_old)
            f_vel_d = (self._f_den_d - self._f_denOld_d) / dtime_old
            f_acc_d = (-x_d * f_mu_d - beta * f_vel_d) / (gamma + 0.5 * beta * dtime_old + 0.5 * (dt_r ** 2) * x_d * Lpos_d)
            f_vel_d.add_(f_acc_d, alpha=0.5 * dtime_old)
            self._f_denOld_d.copy_(self._f_den_d - dt * f_vel_d + (0.5 * dt ** 2) * f_acc_d)
    
# =====================================================================================

    def do_step_update(self) -> None:
        """
        Update the PFC density field using the selected time integration scheme.
        
        Performs one time step of the PFC evolution equation using the time integration
        method specified by `_update_scheme`. The method operates in Fourier space for
        computational efficiency and automatically handles the FFT/iFFT transformations.
        
        Returns
        -------
        f_den_d : torch.Tensor
            Updated density field in Fourier space. The real-space density field
            is automatically updated in `self._den_d` via inverse FFT.
            
        Raises
        ------
        ValueError
            If the specified update_scheme is not supported.
            
        Notes
        -----
        This method uses precomputed linear terms for efficiency. The appropriate
        update method is selected based on `self._update_scheme` and called with
        the corresponding precomputed Fourier-space operators.
        """

        # Call the selected update method with precomputed constants
        if self._update_scheme == '1st_order':
            self._f_den_d = self.update_density(self._f_Lterm_d)
        elif self._update_scheme == '2nd_order':
            self._f_den_d = self.update_density(self._f_Lterm0_d, self._f_Lterm1_d, self._f_Lterm2_d, self._f_Lterm3_d)
        elif self._update_scheme == 'exponential':
            self._f_den_d = self.update_density(self._f_Lterm0_d, self._f_Lterm1_d)
        else:
            raise ValueError(f"Unknown update_scheme: {self._update_scheme}")

        # Reverse FFT of the updated density field
        torch.fft.irfftn(self._f_den_d, s=self._den_d.shape, out=self._den_d)

# =====================================================================================

    def _update_density_1(self, f_Lterm_d: torch.Tensor) -> None:
        """
        First-order time integration scheme.
        
        Implements the first-order method for PFC density evolution.
        
        Parameters
        ----------
        f_Lterm_d : torch.Tensor
            Precomputed linear operator in Fourier space, 1/(1 + dt*k^2*L).

        Returns
        -------
        f_den_new : torch.Tensor
            Updated density field in Fourier space.

        Notes
        -----
        This is a private method used internally by `do_step_update()`.
        The scheme has first-order accuracy in time but may require
        smaller time steps for stability:

            n^(n+1) = (n^(n) - dt*k^2*N^(n)) / (1 + dt*k^2*L)
        """

        # Parameters
        _, g2, g3, *_ = self._update_scheme_params

        # Forward FFT of the nonlinear density terms (in-place)
        torch.fft.rfftn(self._den_d.pow(2), out=self._f_den2_d)
        torch.fft.rfftn(self._den_d.pow(3), out=self._f_den3_d)

        # Nonlinear term in-place: self._f_tmp_d = M*N = M*(g3*self._f_den3_d/3 - g2*self._f_den2_d/2)
        torch.mul(self._f_den3_d, g3 / 3, out=self._f_tmp_d)
        self._f_tmp_d.sub_(self._f_den2_d, alpha=g2 / 2)
        self._f_tmp_d.mul_(self._mob_d)

        # Update the density field in-place
        self._f_den_d.sub_(self._f_tmp_d, alpha=self._dtime)
        self._f_den_d.mul_(f_Lterm_d)

        return self._f_den_d
    
# =====================================================================================

    def _update_density_2(self, f_Lterm0_d: torch.Tensor, f_Lterm1_d: torch.Tensor, f_Lterm2_d: torch.Tensor, f_Lterm3_d: torch.Tensor) -> None:
        """
        Second-order time integration scheme with an inertial term.

        Implements a second-order accurate three-level method for the
        evolution equation gamma*d2n/dt2 + beta*dn/dt = alpha^2*lap(mu).

        Parameters
        ----------
        f_Lterm0_d : float
            Precomputed constant 4*gamma.
        f_Lterm1_d : float
            Precomputed constant 2*dt^2*alpha^2.
        f_Lterm2_d : torch.Tensor
            Precomputed operator 2*dt^2*alpha^2*k^2*L.
        f_Lterm3_d : torch.Tensor
            Precomputed operator 2*gamma + beta*dt + dt^2*alpha^2*k^2*L.

        Returns
        -------
        f_den_new : torch.Tensor
            Updated density field in Fourier space.

        Notes
        -----
        This is a private method used internally by `do_step_update()`.
        Both time derivatives are approximated by central differences, the
        linear part of the chemical potential, L*n, is evaluated as the mean
        of steps n+1 and n-1, and the nonlinear part, N, explicitly at step n.
        All terms are thereby centered at step n, which makes the scheme
        second-order accurate in time:

            (2*gamma + beta*dt + dt^2*alpha^2*k^2*L) n^(n+1) =
                4*gamma*n^(n) + (beta*dt - 2*gamma - dt^2*alpha^2*k^2*L) n^(n-1)
                - 2*dt^2*alpha^2*k^2*N^(n)

        which is evaluated in the equivalent increment form

            n^(n+1) = n^(n-1) + (4*gamma*(n^(n) - n^(n-1))
                      - 2*dt^2*alpha^2*k^2*(L*n^(n-1) + N^(n))) / (2*gamma + beta*dt + dt^2*alpha^2*k^2*L)

        in which the k = 0 mode (the mean density) is conserved exactly, also in
        floating-point arithmetic. The linear part is unconditionally stable for
        L >= 0. The density at the previous step is stored in `self._f_denOld_d`
        and is initialized by `_set_previous_density()` (second-order Taylor
        expansion), which retains second-order accuracy also over the first time
        step. The update is done in-place, without copies of the density field.
        """
        # Parameters
        _, g2, g3, *_ = self._update_scheme_params

        # Forward FFT of the nonlinear density terms (in-place)
        torch.fft.rfftn(self._den_d.pow(2), out=self._f_den2_d)
        torch.fft.rfftn(self._den_d.pow(3), out=self._f_den3_d)

        # Nonlinear term in-place: self._f_tmp_d = 2*dt^2*alpha^2*M*N = f_Lterm1_d*M*(g3*self._f_den3_d/3 - g2*self._f_den2_d/2)
        torch.mul(self._f_den3_d, f_Lterm1_d * g3 / 3, out=self._f_tmp_d)
        self._f_tmp_d.sub_(self._f_den2_d, alpha=f_Lterm1_d * g2 / 2)
        self._f_tmp_d.mul_(self._mob_d)

        # Remaining terms of the increment (with opposite sign): + 2*dt^2*alpha^2*k^2*L*n^(n-1) - 4*gamma*(n^(n) - n^(n-1))
        self._f_tmp_d.addcmul_(f_Lterm2_d, self._f_denOld_d)
        self._f_tmp_d.add_(self._f_denOld_d, alpha=f_Lterm0_d)
        self._f_tmp_d.sub_(self._f_den_d, alpha=f_Lterm0_d)
        self._f_tmp_d.div_(f_Lterm3_d)

        # New density in-place, in the buffer holding step n-1: n^(n+1) = n^(n-1) - self._f_tmp_d
        self._f_denOld_d.sub_(self._f_tmp_d)

        # Swap buffers: self._f_den_d now holds step n+1 and self._f_denOld_d holds step n
        self._f_den_d, self._f_denOld_d = self._f_denOld_d, self._f_den_d

        return self._f_den_d
    
# =====================================================================================

    def _update_density_exp(self, f_Lterm0_d: torch.Tensor, f_Lterm1_d: torch.Tensor) -> None:
        """
        Exponential time integration scheme.
        
        Implements an exponential time integrator that provides good
        stability properties in phase field modeling.
        
        Parameters
        ----------
        f_Lterm0_d : torch.Tensor
            Precomputed operator (exp(-k^2*L*dt) - 1)/L (with the limit -k^2*dt for L = 0).
        f_Lterm1_d : torch.Tensor
            Precomputed operator exp(-k^2*L*dt).

        Returns
        -------
        f_den_new : torch.Tensor
            Updated density field in Fourier space.

        Notes
        -----
        This is a private method used internally by `do_step_update()`.
        The linear part is integrated exactly and the nonlinear part is held
        constant over the time step (first-order exponential time differencing):

            n^(n+1) = exp(-k^2*L*dt)*n^(n) + (exp(-k^2*L*dt) - 1)/L*N^(n)
        """

        # Parameters
        _, g2, g3, *_ = self._update_scheme_params

        # Forward FFT of the nonlinear density terms
        torch.fft.rfftn(self._den_d.pow(2), out=self._f_den2_d)
        torch.fft.rfftn(self._den_d.pow(3), out=self._f_den3_d)

        # Nonlinear term in-place: self._f_tmp_d = N = g3*self._f_den3_d/3 - g2*self._f_den2_d/2
        torch.mul(self._f_den3_d, g3 / 3, out=self._f_tmp_d)
        self._f_tmp_d.sub_(self._f_den2_d, alpha=g2 / 2)

        # Update self._f_den_d in-place
        self._f_tmp_d.mul_(f_Lterm0_d)
        self._f_den_d.mul_(f_Lterm1_d)
        self._f_den_d.add_(self._f_tmp_d)

        return self._f_den_d

# =====================================================================================

    def evaluate_energy(self, include_total: bool = False) -> Union[Tuple[np.ndarray, float], Tuple[np.ndarray, float, float]]:
        """
        Evaluate the PFC energy.

        Computes the free energy density of the system using the phase field
        crystal energy functional.

        Parameters
        ----------
        include_total : bool, optional
            If True, include the integrated total energy as a third return
            value. Defaults to False to preserve the legacy two-value return.

        Returns
        -------
        ene : ndarray
            Energy-density field on CPU with shape [nx, ny, nz].
        ene_av : float
            Average free energy density.
        ene_tot : float, optional
            Integrated total energy, returned only when ``include_total=True``.

        Notes
        -----
        Energy is computed in Fourier space for efficiency and transformed
        back to real space for local energy density visualization.
        """

        if self._verbose: tstart = time.time()

        # Grid
        nx,ny,nz = self._ndiv

        # Parameters
        g1, g2, g3, *_ = self._update_scheme_params
        if self._verbose: print(f"Evaluating energy with parameters: g1={g1}, g2={g2}, g3={g3}")

        # Evaluate convolution in Fourier space and retrieve the result back to real space
        self._tmp_d = torch.fft.irfftn(self._f_den_d*self._C2_d, s=self._tmp_d.shape)
        
        # Evaluate free energy (on device)
        self._tmp_d = g1*self._den_d.pow(2)/2 - g2*self._den_d.pow(3)/6 + g3*self._den_d.pow(4)/12 - 0.5*self._den_d.mul(self._tmp_d)

        # Share the reduction used for the average and, optionally, total energy
        ene_sum       = torch.sum(self._tmp_d)
        ene_sum_value = ene_sum.item()
        ene_av        = ene_sum_value / (nx * ny * nz)

        # Copy the resulting energy back to host
        ene = self._tmp_d.detach().to('cpu', copy=True).numpy()

        if self._verbose:
            tend = time.time()
            print(f'Time to evaluate energy: {tend-tstart:.3f} s')

        if include_total:
            ene_tot = ene_sum_value * np.prod(self._ddiv)
            return ene, ene_av, float(ene_tot)
        return ene, ene_av

# =====================================================================================

    def evaluate_chemical_potential(self) -> Tuple[np.ndarray, float]:
        """
        Evaluate the chemical potential.

        Computes the chemical potential of the system using the phase field
        crystal energy functional.

        Returns
        -------
        chem_pot : ndarray of float, shape (nx, ny, nz)
            Chemical potential field on CPU.
        chem_pot_av : float
            Average chemical potential.
            
        Notes
        -----
        This is the functional derivative of the free-energy density returned
        by :meth:`evaluate_energy`. The pair-correlation contribution is the
        negative convolution ``C2 * density``.
        """

        if self._verbose: tstart = time.time()

        # Grid
        nx,ny,nz = self._ndiv

        # Parameters
        g1, g2, g3, *_ = self._update_scheme_params
        if self._verbose: print(f"Evaluating chemical potential with parameters: g1={g1}, g2={g2}, g3={g3}")

        # Evaluate convolution in Fourier space and retrieve the result back to real space
        self._tmp_d = torch.fft.irfftn(self._f_den_d*self._C2_d, s=self._tmp_d.shape)
        
        # Evaluate chemical potential (on device)
        self._tmp_d = g1*self._den_d - g2*self._den_d.pow(2)/2 + g3*self._den_d.pow(3)/3 - self._tmp_d

        # Evaluate the average chemical potential
        chem_pot_av = torch.sum(self._tmp_d) / (nx * ny * nz)

        # Copy the resulting chemical potential back to host
        chem_pot = self._tmp_d.detach().to('cpu', copy=True).numpy()

        if self._verbose:
            tend = time.time()
            print(f'Time to evaluate chemical potential: {tend-tstart:.3f} s')

        return chem_pot, chem_pot_av.item()

# =====================================================================================

    def evaluate_grand_potential_energy(self, density: Optional[np.ndarray] = None, energy: Optional[np.ndarray] = None, chemical_potential: Optional[np.ndarray] = None, chemical_potential_av: Optional[float] = None) -> Tuple[np.ndarray, float]:
        """
        Evaluate the grand potential PFC energy density.

        Computes the grand potential energy density of the system using the PFC
        energy functional, the density field and the chemical potential.

        Parameters
        ----------
        density : ndarray of float, shape (nx,ny,nz), optional
            Density field.
        energy : ndarray of float, shape (nx,ny,nz), optional
            Free energy density.
        chemical_potential : ndarray of float, shape (nx,ny,nz), optional
            Chemical potential field.
        chemical_potential_av : float, optional
            Average chemical potential. If `None`, computed from `chemical_potential`.

        Returns
        -------
        grand_potential_energy : torch.Tensor
            Grand potential energy density field with shape [nx, ny, nz].
        grand_potential_energy_av : float
            Average grand potential energy density.

        Notes
        -----
        """

        if self._verbose: tstart = time.time()

        if density is None:
            density, _ = self.get_density()
        if energy is None:
            energy, _ = self.get_energy()
        if chemical_potential is None:
            chemical_potential, _ = self.get_chemical_potential()
        if chemical_potential_av is None:
            chemical_potential_av = np.mean(chemical_potential)  # Average chemical potential

        # Evaluate the grand potential energy
        grand_potential_energy = energy - chemical_potential_av * density

        # Evaluate the average of the grand potential energy
        grand_potential_energy_av = np.mean(grand_potential_energy)

        if self._verbose:
            tend = time.time()
            print(f'Time to evaluate energy: {tend-tstart:.3f} s')

        return grand_potential_energy, grand_potential_energy_av.item()

# =====================================================================================

    def get_phase_field(self) -> Union[np.ndarray, List[np.ndarray]]:
        """
        Evaluate phase field using wavelet filtering.
        
        Computes the phase field by applying wavelet convolution followed by
        Gaussian smoothing. The phase field identifies crystalline regions
        and their orientations within the PFC density field.
        
        Returns
        -------
        pf : ndarray of float, shape (nx,ny,nz) or list of such arrays
            Phase field(s) on CPU. Returns a single array for isotropic kernels
            or a list of arrays for directional analysis with multiple kernels.
            
        Notes
        -----
        The method automatically handles both single and multiple wavelet kernels
        for comprehensive grain orientation analysis.
        """

        if self._verbose: tstart = time.time()

        def compute_pf(f_wavelet_d: torch.Tensor) -> np.ndarray:
        #def compute_pf(f_wavelet_d, k2_d, varGauss, f_den_d, normalizePF):
            # Perform the first convolution and retrieve the result to real space
            torch.fft.irfftn(self._f_den_d * f_wavelet_d, s=self._tmp_d.shape, out=self._tmp_d)

            # Only keep positive values
            self._tmp_d = torch.where(self._tmp_d < 0.0, torch.tensor(0.0, device=self._device), self._tmp_d)

            # Perform forward FFT
            torch.fft.rfftn(self._tmp_d, s=self._tmp_d.shape, out=self._f_tmp_d)

            # Perform the second convolution and retrieve the result to real space
            torch.fft.irfftn(self._f_tmp_d * self._f_pf_smoothing_kernel_d, s=self._tmp_d.shape, out=self._tmp_d)

            # Normalize the phase field to lie in the range [0, 1]
            if self._normalize_pf:
                pf_min = torch.min(self._tmp_d)
                pf_max = torch.max(self._tmp_d)
                self._tmp_d.sub_(pf_min)
                self._tmp_d.div_(pf_max - pf_min + 1.0e-15)  # Avoid division by zero

            return self._tmp_d.detach().to('cpu', copy=True).numpy()

        # Check if f_wavelet_d is a list
        if isinstance(self._f_pf_kernel_d, list):
            # If it is a list, compute pf for each f_wavelet_d
            pf_list = [compute_pf(wavelet) for wavelet in self._f_pf_kernel_d]

            if self._verbose:
                 tend = time.time()
                 print(f'Time to evaluate phase field: {tend-tstart:.3f} s')

            return pf_list
        else:
            # If it is not a list, compute pf for the single f_wavelet_d
            pf = compute_pf(self._f_pf_kernel_d)

            if self._verbose:
                 tend = time.time()
                 print(f'Time to evaluate phase field: {tend-tstart:.3f} s')

            return pf
        
# =====================================================================================
