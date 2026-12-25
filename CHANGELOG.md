# Changelog

All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased] - 2026-12-01

### Added

- Added `set_domain_size()` in `pypfc` to change the physical size of the simulation domain in place, keeping the grid (`ndiv`) and the density values at the grid points (affine stretch, unchanged mean density). The wave vectors, the pair correlation function, the directional correlation kernel and phase field kernels (if set) and the time integration operators are re-evaluated. Typical use: relaxing a periodic bicrystal to zero stress normal to the grain boundaries, where a change of the number of lattice planes otherwise leaves the grains uniformly strained
- Added `ideal_plane_spacing()` in `pypfc_base` to evaluate the spacing of the lattice planes normal to an arbitrary direction (or coordinate axis) for a given crystal orientation and structure (FCC, BCC, SC)
- Added `measure_grain_strain()` in `pypfc_base` to evaluate the uniform strain of each grain of a periodic multicrystal normal to its grain boundaries (planar, normal to any coordinate axis, any number of grain boundaries), from a fit of the lattice plane positions in the grain interiors
- Added the configuration parameter `mobility_m0` and the methods `set_mobility_m0()` and `get_mobility_m0()` in `pypfc`. The time integration schemes use the mobility operator M(k) = k^2 + m0 for k != 0 (M(0) = 0) in place of k^2. The default, m0 = 0, gives the conserved PFC dynamics, unchanged. With m0 > 0, long-wavelength density modulations, which relax slowly under the conserved dynamics, relax at a rate set by m0, while the mean density is conserved exactly and the stationary states are unchanged. This accelerates the equilibration of large domains considerably (e.g. by a factor of about 10 for a bicrystal of 60 lattice parameters, at the same time step), at the price of a non-physical path to equilibrium. The value is written to the setup file and to the `simulation` group of HDF5 files
- Added `get_dsc_lattice()` in `pypfc_base` to evaluate the DSC lattice of a bicrystal (reduced basis, cell volume and Sigma) from the orientations of the two crystals (FCC, BCC, SC, any CSL misorientation), using exact integer arithmetic. For a given grain boundary plane, it also returns the in-plane DSC cell, the in-plane cell of the projection of the DSC lattice onto the plane, and the step height. Note that relative translations of the crystals by DSC vectors give equivalent bicrystals only if the grain boundary planes are displaced accordingly (see the docstring)
- Added the optional argument `xtal_shift` to `do_bicrystal()` in `pypfc_pre`, for rigid translations of the two crystal lattices (general displacement vectors), e.g. to sample relative translations of the crystals at the grain boundaries

### Changed

- `get_domain_size()` in `pypfc_grid` now returns a copy of the domain size, so that modifying the returned array does not change the internal state

### Fixed

- Corrected `expand_minimum_domain()` in `pypfc_base`: round-off in the minimum periodic domain size (e.g. 0.9999999999999998 instead of 1) could double the number of repetitions (e.g. a domain size of 2 instead of the target 1 along z)
- Corrected `set_C2_d()` in `pypfc`: the operators of the time integration scheme are now updated (previously, a correlation function set after construction was used in energy evaluations but not in the time integration)
- Corrected `set_phase_field_smoothing_kernel()` in `pypfc`: `pf_gauss_var=None` now keeps the current variance, as documented (previously it raised an error)

### Deprecated

### Removed

### Security

## [0.1.0] - 2026-11-16

### Added

- Added a placeholder for a documentation page on the pyPFC GUI.
- Added a primitive pyPFC GUI in `pypfc_gui.py` to inspect and work on data files saved in the new HDF5-based file format.
- Added the total, integrated, energy as an optional output from `evaluate_energy()` and `get_energy()` in `pypfc` class
- Added `evaluate_grand_potential_energy()` and `get_grand_potential_energy()` in `pypfc` class to evaluate and retrieve the grand potential energy density
- Added `evaluate_chemical_potential()` and `get_chemical_potential()` in `pypfc` class to evaluate and retrieve the chemical potential
- Added the possibility to define a strained density field in `generate_density_field()` and `do_polycrystal()` in `pypfc_pre` class
- Added more model alternatives in `do_polycrystal()` in `pypfc_pre` class
- Added `save_hdf5()` and `load_hdf5()` in `pypfc_io` to handle saving and loading files in HDF5 format
- Added `get_atom_bond_data()` in `pypfc_base` class to evaluate min/max atom bond angles and bond lengths
- Added `interpolate_gb_from_phase_field()` in `pypfc_base` class to interpolate phase field iso-contours representing bicrystal GBs
- Added `minimum_periodic_domain()` in `pypfc_base` class to find the minimum periodic 3D domain for a given crystal structure and GB configuration
- Added `get_csl_config()` in `pypfc_base` class to generate CSL configurations for symmetric tilt or twist GBs
- Added `expand_minimum_domain()` in `pypfc_base` class to repeat a minimum domain size to match a target domain size

### Changed

- Changed internally in `interpolate_density_maxima()` in `pypfc_base` class to highlight that additional input arguments beyond the density can be arbitrary fields, not just phase fields
- Improved performance of `interpolate_density_maxima()` in `pypfc_base` by a factor of approximately 2.5-3 on CPU (separable maximum filter, vectorized clustering of maxima, local tri-quadratic interpolation of field values instead of global spline prefiltering) and by more than an order of magnitude when running on a CUDA device (maxima detected on the GPU)
- The `'2nd_order'` time integration scheme in `pypfc` (evolution equation with an inertial term, gamma*d2n/dt2 + beta*dn/dt = alpha^2*lap(mu)) is now second-order accurate in time: the linear part of the chemical potential is centered over steps n+1 and n-1 (previously implicit at step n+1, which made the scheme first-order accurate), the density at the previous time step is initialized by a start-up step that is second-order accurate and robust for time steps that do not resolve the fastest modes, and the update is written in an increment form that conserves the mean density exactly in floating-point arithmetic. `gamma` must be positive (use `'1st_order'` for `gamma = 0`)
- Improved performance of the time integration in `pypfc` by removing temporary arrays from the update functions: `'1st_order'` is approximately 13% faster on GPU and 1.85 times faster on CPU, `'2nd_order'` is approximately 10-20% faster
- Added a description of the time integration schemes to the documentation
- `get_update_scheme()` in `pypfc` now returns the name of the current time integration scheme ('1st_order', '2nd_order' or 'exponential'), matching `set_update_scheme()`. Previously, it (re)built the precomputed operators of the scheme and returned the update method; this is now done by the private method `_build_update_scheme()`. `set_update_scheme()` now rejects unknown scheme names before changing the state of the simulation object

### Fixed

- Added the missing parameters `g1`, `g2` and `g3` to `evaluate_energy()` in `pypfc` class
- Corrected the `'2nd_order'` time integration scheme in `pypfc`: the density at the previous time step was overwritten by the current density before being used, which reduced the scheme to the `'1st_order'` scheme with a rescaled time step. The previous-step density is now retained, switching to `'2nd_order'` after construction is now possible, and `update_scheme_params` given as a list (or with `g2 = 0` or `g3 = 0`) no longer raises an error
- Corrected memory aliasing on the CPU device in `pypfc`: `get_density()`, `get_energy()`, `get_chemical_potential()` and `get_phase_field()` returned NumPy views of internal tensors, and `set_density()` kept a reference to the input array, so that returned arrays and the input density array were overwritten by subsequent time steps or evaluations (e.g. a previously returned density silently changed to the current one, and a second call to `get_phase_field()` overwrote the first result). These methods now copy the data, and `set_density()` also converts the input to the floating-point precision of the simulation. Behavior on GPU devices is unchanged
- Corrected the metadata written by `ex06_hdf5_file_io.py`: the time integration scheme was stored as the string representation of a bound method (including a memory address) instead of the scheme name
- Corrected `set_dtime()` in `pypfc`: the precomputed operators of the time integration scheme are now updated (previously, a changed time step was ignored by the `'2nd_order'` and `'exponential'` schemes), and for the `'2nd_order'` scheme the density at the previous time step is re-evaluated for the new time step
- Corrected the `'exponential'` time integration scheme in `pypfc`: it could not be set up (reference to the undefined attribute `_dtype_torch`), and the factor (exp(-k^2*L*dt) - 1)/L is now evaluated accurately where L is zero or close to zero (using `expm1()` and the exact limit; previously a substitution L = 1e-12 caused relative errors of order 1e-4 to 1e-3 at modes on the peaks of C2)
- Corrected an error in the evaluation of the chemical potential in `evaluate_chemical_potential()` in `pypfc`
- Corrected `get_csl_config()` in `pypfc_base`: symmetry-equivalent configurations are now removed (e.g. `[001]` tilt angles are limited to (0, 90] deg), Sigma and the misorientation angle are evaluated correctly for arbitrary axes `[hkl]` (previously only valid for `[001]`), Sigma is always odd and identical for SC/BCC/FCC, Sigma = 1 entries are excluded, and the documented `theta_deg` key is now returned
- Corrected `interpolate_density_maxima()` in `pypfc_base`: density maxima centered between grid points are no longer missed (non-strict maximum detection), maxima are merged across periodic boundaries (previously duplicated), positions are refined to sub-grid precision as documented (previously grid-snapped), and field values (density, energy, additional fields) are interpolated at the refined positions of all atoms (previously, additional fields were misassigned after merging)

## [0.0.4] - 2025-12-19

### Added

- Added SECURIY.md with info on security-related matters
- Function `get_xtal_nearest_neighbors()` in `pypfc_base` class to define the number of nearest neighbors and neighbor distances for different crystal structures
- Function `get_csp()` in `pypfc_base` class for evaluation of the centro-symmetry parameter (CSP)
- Function `do_ovito_csp()` in `pypfc_ovito` class for evaluation of the centro-symmetry parameter (CSP) using Ovito
- Example `ex05_structure_analysis.py`, demonstrating the new `get_csp()` and `do_ovito_csp()` methods
- Added check that all entries in ndiv are even numbers in `pypfc_grid`
- Added the option of generating a cylindrical single crystal in `do_single_crystal()` in `pypfc_pre`.

### Changed

- Changed the documentation into MkDocs format, using docstrings for automatized documentation
- Updated README.md with documentation notes
- Updated README.md with a Table of Contents
- Improved performance of `interpolate_density_maxima()` method by ~5%
- `evaluate_k2_d` is now done directly on the device by torch functionality in `pypfc_base`

### Fixed

- Added declaration and typing of class variable `alpha` in `pypfc_base` class
- Corrected typos in README.md
- Fixed missing closing quote in pyproject.toml
- Fixed the arguments used to initialize `pypfc_grid` in class `pypfc_ovito`

### Deprecated

- [Add any deprecated features here]

### Removed

- [Add any removed features here]

### Security

- [Add any security updates here]

## [0.0.3] - 2024-09-23

### Added

- Third release of pyPFC on PyPI, considered to be the initial public version.
