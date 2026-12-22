#
# Copyright (c) 2026 TITAN Contributors (cf. AUTHORS.md).
#
# This file is part of TITAN 
# (see https://github.com/strath-ace/TITAN).
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
#
"""configuration module."""
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
import shutil
import pickle
import copy
import datetime as dt
from ..Geometry import component as Component
from ..Geometry import assembly as Assembly
from ..Dynamics import dynamics, propagation
from ..Dynamics import collision
from ..Output import output
from ..Model import planet, vehicle, drag_model
from ..Aerothermo import bloom
from ..Thermal import pato
from ..Geometry import gmsh_api as GMSH

class Collision_options():
    """Store collision detection and response settings.

    The options control collision activation, post-fragmentation stepping,
    restitution, contact stabilization, and collision-mesh tolerances.
    """

    def __init__(self, post_fragmentation_iters = 0,
                 post_fragmentation_timestep = 0.0,
                 elastic_factor = 1.0,
                 max_depth = 1E-6,
                 mesh_factor = 1E-3):

        self.flag = False
        self.post_fragmentation_iters = post_fragmentation_iters
        self.post_fragmentation_timestep = post_fragmentation_timestep
        self.elastic_factor = elastic_factor
        self.max_depth = max_depth
        self.mesh_factor = mesh_factor
        self.use_legacy = False
        self.stabilisation = 'split'
        self.relax_period = 0.2
        self.slop = 1e-6

class Trajectory():
    """Represent the user-defined trajectory state.

    :ivar altitude: Geodetic altitude in metres.
    :ivar gamma: Flight-path angle in radians.
    :ivar chi: Heading angle in radians.
    :ivar velocity: Velocity magnitude in metres per second.
    :ivar latitude: Geodetic latitude in radians.
    :ivar longitude: Geodetic longitude in radians.
    """

    def __init__(self, altitude = 0, gamma = 0, chi = 0, velocity = 0, 
              latitude = 0, longitude = 0):
        """Initialize a trajectory from altitude, angles, and velocity.

        :param altitude: Geodetic altitude in metres.
        :type altitude: float
        :param gamma: Flight-path angle in radians.
        :type gamma: float
        :param chi: Heading angle in radians.
        :type chi: float
        :param velocity: Velocity magnitude in metres per second.
        :type velocity: float
        :param latitude: Geodetic latitude in radians.
        :type latitude: float
        :param longitude: Geodetic longitude in radians.
        :type longitude: float
        """
        
        #: [meters] Altitude value.
        self.altitude = altitude

        #: [radians] Flight Path Angle value.
        self.gamma = gamma
        
        #: [radians] Heading Angle value.
        self.chi = chi  

        #: [meters/second] Velocity value.
        self.velocity = velocity

        #: [radians] Latitude value.
        self.latitude = latitude

        #: [radians] Longitude value.
        self.longitude = longitude

class Meshing():
    """Hold mesh-size settings for surface and far-field regions."""

    def __init__(self):
        """Initialize the default far-field and surface mesh sizes."""
        self.far_size = 0.5
        self.surf_size = 0.5


#FENICS class
class Fenics():
    """ FEniCS class

        Class to store the user-defined information for the structural dynamics simulation using FEniCS
    """

    def __init__ (self, E = 68e9, FENICS = False, FE_MPI = False, FE_MPI_cores = 12, FE_verbose = False):
        """Configure structural analysis with FEniCS.

        :param E: Young's modulus in pascals.
        :type E: float
        :param FENICS: Whether to enable the FEniCS solver.
        :type FENICS: bool
        :param FE_MPI: Whether to run the solver with MPI.
        :type FE_MPI: bool
        :param FE_MPI_cores: Number of MPI processes to use.
        :type FE_MPI_cores: int
        :param FE_verbose: Whether to print solver progress information.
        :type FE_verbose: bool
        """

        #: [Pa] Young Modulus
        self.E = E

        #: [bool] Flag value indicating if MPI is to be used for FEniCS
        self.FE_MPI = FE_MPI # uses MPI for FE if True

        #: [int] Flag value indicating the number of cores if **FE_MPI=True**
        self.FE_MPI_cores = FE_MPI_cores # Number of MPI cores

        #: [bool] Flag value indicating the verbosity of FEniCS solver
        self.FE_verbose = FE_verbose # printing FE progress (for debugging)

        self.FE_freq = 1

class Dynamics():
    """ Dynamics class

        A class to store the user-defined dynamics options for the simulation
    """

    def __init__(self, time_step = 0, time = 0, propagator = 'help'):
        """Set the simulation time, nominal step, and propagation method.

        :param time_step: Nominal integration step in seconds.
        :type time_step: float
        :param time: Initial simulation time in seconds.
        :type time: float
        :param propagator: Name of the integration method to configure.
        :type propagator: str
        """

        #: [seconds] Physical time of the simulation.
        self.time = time

        #: [seconds] Value of the time-step.
        self.time_step = time_step

        #: [ECEF/Geodetic] Frame of specified input state
        self.trajectory_frame = 'geodetic'

        self.trajectory_epoch = '1970-01-01 00:00:00.00'

        self.trajectory_state = np.zeros(6)
        #: [str] Name of the propagator to be used in the dynamics (options - euler, ).
        self.propagator = propagator

        #: [callable] The function that is called for propagation, 
        self.prop_func = propagation.explicit_euler
        # ^ of signature prop_func(state_vectors,state_vectors_prior,derivatives_prior,dt,titan,options) -> new_state_vectors, new_derivatives
        
        #: [int] Number of previous states to hold
        self.n_states_to_hold = 0

        #: [int] Number of previous derivatives to hold
        self.n_derivs_to_hold = 0

        self.augmented_state = True

        self.prop_warning = ('''
        No Propagator selected! Selecting Euler, see list for options
                            

        ## Current implented time integrators (define in cfg under [Time] as Time_integration='')...

        ## Constant time-step methods  
        ## - euler : Euler method
        ## - bwd   : Backward difference, using information from 1 previous time step (2nd order)
        ## - AB[N] : Adams-Bashford Nth order for N = 2-5 (AB2,...,AB5), using information from N-1 previous time step(s)
        ## - RK[N] : Runge-Kutte Nth order for N = 2-5 (RK2,...,RK5), using information from N flow solves per time step
            
        ## Adaptive integration methods  
        ## - adapt_AB[N_AB]_RK[N_RK] : High angular accelerations trigger a switch from AB[N] to a determined RK method up to order N

        ## Adaptive time-step methods (via scipy.integrate)
        ## - RK23    : Time stepping according to 3rd order Runge-Kutta with 2nd order error control
        ## - RK45    : Time stepping according to 5th order Runge-Kutta with 4th order error control
        ## - DOP853  : The DOP8(5,3) adaptive algorithm 
        ## See docs.scipy.org/doc/scipy/reference/integrate.html for more info
        
        ## Legacy Dynamics Implementation (deprecated)
        ## legacy_euler : Prior Euler method
        ## legacy_bwd   : Prior backward difference method for position updates
        ''')


class CFD():
    """CFD."""
    def __init__(self, solver = 'NAVIER_STOKES', cfl = 0.5, iters= 1, muscl = 'NO', conv_method = 'AUSM', adapt_iter = 2, cores = 1, cfd_restart = False, restart_grid = 0, restart_iter = 0):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.

        :param solver: Value for solver.
        :type solver: Any
        :param cfl: Value for cfl.
        :type cfl: Any
        :param iters: Value for iters.
        :type iters: Any
        :param muscl: Value for muscl.
        :type muscl: Any
        :param conv_method: Value for conv method.
        :type conv_method: Any
        :param adapt_iter: Value for adapt iter.
        :type adapt_iter: Any
        :param cores: Value for cores.
        :type cores: Any
        :param cfd_restart: Value for cfd restart.
        :type cfd_restart: Any
        :param restart_grid: Value for restart grid.
        :type restart_grid: Any
        :param restart_iter: Value for restart iter.
        :type restart_iter: Any"""
        
        #: [str] Name of the CFD solver
        self.solver = solver

        #: [float] Value of CFL
        self.cfl = cfl

        #: [int] Maximum number of CFD iterations
        self.iters = iters

        #: [bool] Flag value indicating MUSCL reconstruction
        self.muscl = muscl

        #: [str] Name of the convective scheme
        self.conv_method = conv_method

        #: [int] Number of mesh adaptations
        self.adapt_iter = adapt_iter

        #: [int] Number of cores to run the CFD simulation
        self.cores = cores

        #: [bool] Flag to restart from a CFD solution
        self.cfd_restart = cfd_restart

        #: [bool] Iteration of adaptated grid to be used at restart of a CFD simulation
        self.restart_grid = restart_grid

        #: [bool] TITAN iteration to be used for the restart of a CFD simulation
        self.restart_iter = restart_iter                

class Bloom():
    """Bloom."""
    def __init__(self, flag = False, layers = 20, spacing = 0.0006, growth_rate = 1.075):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
        :param flag: Flag for flag.
        :type flag: bool
        :param layers: Value for layers.
        :type layers: Any
        :param spacing: Value for spacing.
        :type spacing: Any
        :param growth_rate: Value for growth rate.
        :type growth_rate: Any"""

        #: [bool] Flag value indicating the use of Bloom to generate the boundary layer mesh
        self.flag = flag

        #: [int] Number of Layers in the boundary layer
        self.layers = layers

        #: [float] Value of spacing of the first element in the boundary layer
        self.spacing = spacing

        #: [float] Value of the growth rate, starting at the first element
        self.growth_rate = growth_rate

class Amg():
    """Amg."""
    def __init__(self, flag = False, p=4,c = 100000, hgrad = 1.6, sensor = 'Mach'):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
        :param flag: Flag for flag.
        :type flag: bool
        :param p: Value for p.
        :type p: Any
        :param c: Value for c.
        :type c: Any
        :param hgrad: Value for hgrad.
        :type hgrad: Any
        :param sensor: Value for sensor.
        :type sensor: Any"""

        #: [bool] Flag value indicating the use of Bloom to adapt the mesh
        self.flag = flag

        #: [int] Value of the p-norm (options - 1, 2, 4).
        self.p = p

        #: [int] Value of the complex number for mesh adaptation:
        #: an higher complex number increases the size of the vertex
        self.c = c

        #: [float] Value of the hgrad
        self.hgrad = hgrad

        #: [str] Name of the sensor field to be used in the adaptation
        self.sensor = sensor


class Thermal():
    """Thermal."""
    def __init__(self, ablation = False, ablation_mode = "0D", post_fragment_tetra_ablation = False):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
        :param ablation: Value for ablation.
        :type ablation: Any
        :param ablation_mode: Value for ablation mode.
        :type ablation_mode: Any
        :param post_fragment_tetra_ablation: Value for post fragment tetra ablation.
        :type post_fragment_tetra_ablation: Any"""

        #: [boolean] Flag to perform ablation
        self.ablation = False

        #: [str] Ablation Model (0D, tetra)
        self.ablation_mode = "0D"

        self.post_fragment_tetra_ablation = False

        self.time_fidelity = 1.0

        self.prev_thermal_time = 0.0

        #self.volume_method = 'BLE'

        self.mf_cutoff = 1e-10

        self.excess_mult = 2.5

class PATO():
    """PATO."""
    def __init__(self, flag = False, substeps = 100, n_cores = 6, pato_mode = 'qconv', fstrip = 1, conduction_flag = False):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.

        :param flag: Flag for flag.
        :type flag: bool
        :param time_step: Value for time step.
        :type time_step: Any
        :param n_cores: Integer value for n cores.
        :type n_cores: int
        :param pato_mode: Value for pato mode.
        :type pato_mode: Any
        :param fstrip: Value for fstrip.
        :type fstrip: Any
        :param conduction_flag: Value for conduction flag.
        :type conduction_flag: Any"""


        #: [boolean] Flag to perform PATO simulation
        self.flag = False

        #: [boolean] Flag to perform PATO simulation
        self.substeps = substeps

        #: [int] Number of cores to perform PATO simulation
        self.n_cores = n_cores    

        #: [int] String to define type of boundary condition used in the PATO simulation
        self.Ta_bc = pato_mode #'fixed', 'qconv' or 'ablation' 

        #Fraction of the melted material that is stripped away
        self.fstrip = fstrip

        #: [boolean] Flag to model heat conduction between objects
        self.conduction_flag = conduction_flag


class Radiation():
    """Radiation."""
    def __init__(self, particle_emissions = False,
                 spectral = False, spectral_freq = 10000, phi = 0, theta = 0, wavelengths = [0]):

        #: [boolean] Flag to compute particle emissions
        self.particle_emissions = particle_emissions

        #: [boolean] Flag to compute spectral emissions
        self.spectral = spectral  

        #: [int] Frequency to compute spectral emissions
        self.spectral_freq = spectral_freq                

        self.phi = phi
        self.theta = theta
        self.wavelengths = wavelengths             
class DSMC():


    def __init__(self, mode = 'automatic', cores = 4, acc = 1.0, ppc = 15,  run_adapt = 1, run_unsteady = 1, 
                    run_sample = 1, stats_freq = 1,  Nrepeat = 1, Nevery = 1, Nadapt = 100, Ntotal = 10):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
        :param mode: Value for mode.
        :type mode: str
        :param cores: Value for cores.
        :type cores: Any
        :param acc: Value for acc.
        :type acc: Any
        :param ppc: Value for ppc.
        :type ppc: Any
        :param run_adapt: Value for run adapt.
        :type run_adapt: Any
        :param run_unsteady: Value for run unsteady.
        :type run_unsteady: Any
        :param run_sample: Value for run sample.
        :type run_sample: Any
        :param stats_freq: Value for stats freq.
        :type stats_freq: Any
        :param Nrepeat: Value for nrepeat.
        :type Nrepeat: Any
        :param Nevery: Value for nevery.
        :type Nevery: Any
        :param Nadapt: Value for nadapt.
        :type Nadapt: Any
        :param Ntotal: Value for ntotal.
        :type Ntotal: Any"""

        # [str] Operational mode of SPARTA in TITAN (either manual or automatic) (lets the user perform the SPARTA simulation offline if manual)
        # and provide the solution file back to TITAN to proceed with the re-entry simulation
        self.mode = mode

        # [int] Number of cores used per simulation:

        self.cores = cores

        # [float] Accommodation coefficient
        self.acc = acc 

        # [int] Number of particles per cell
        self.ppc = ppc

        # [list of float] Bounding box of the simulation domain [xmin, xmax, ymin, ymax, zmin, zmax]
        self.domain = []

        # [ndarray of int] Number of cells in each dimension [nx, ny, nz]
        self.grid = np.zeros((3))

        # [float] Number of real to simulated particles ratio
        self.fnum = None

        # [float] Number density
        self.nrho = None

        # [int] number of refinement levels for grid
        self.level = None

        # [float] distance threshold for static grid adaptation relative to surface
        self.adapt_surf_tr = None

        # [ndarray of str] Full list of species supported by the simulation
        self.sp_all = np.array(['N', 'O', 'N2', 'O2'])

        # [ndarray of str] Subset of active species for the current simulation
        self.sp_present = np.array(['N', 'O', 'N2', 'O2'])

        # [list of float] Mass fraction of each species in `sp_present`
        self.sp_frac = []

        # [float] Time step
        self.dt = None

        # [list of list of int] Per-object facet assignments (from STL geometry)
        self.obj_store = []

        # [str] Path to simulation output folder (used by SPARTA)
        self.work_directory = None

        # [int] Number of iterations to carry out grid adaptation
        self.run_adapt = run_adapt

        # [int] Number of iterations to run to reach steady state (post-adaptation)
        self.run_unsteady = run_unsteady

        # [int] Number of iterations to run for sampling (post-unsteady)
        self.run_sample = run_sample

        # [int] Frequency (in timesteps) of logging statistics output in logfile
        self.stats_freq = stats_freq

        # [boolean] Choose whether to write restart file during simulation (2 writes performed by default)
        self.write_restart = False

        # [boolean] Choose whether to write grid results to file during simulation
        self.grid_results = False

        # [str] Direct to the path of the paraview conda environment 
        self.paraview_conda_path = None

        # [int] Frequency of measurements
        self.Nevery = Nevery
        self.Nrepeat = Nrepeat
        self.Nadapt = Nadapt
        self.Ntotal = Ntotal
class Aerothermo():
    """ Aerothermo class

        A class to store the user-defined aerothemo model options
    """

    def __init__(self, heat_model = 'vd', knc_pressure = 1E-4, knc_heatflux = 5E-3, knf = 100, mixture = "air5", SoI_rad = 10.0):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param heat_model: Value for heat model.
:type heat_model: Any
:param knc_pressure: Numeric value for knc pressure.
:type knc_pressure: float
:param knc_heatflux: Value for knc heatflux.
:type knc_heatflux: Any
:param knf: Value for knf.
:type knf: Any
:param mixture: Value for mixture.
:type mixture: Any
:param SoI_rad: Value for soi rad.
:type SoI_rad: Any"""

        #: [str] Name of the heatflux model to be used
        self.heat_model = heat_model

        #: [float] Value of the continuum knudsen for the pressure computation
        self.knc_pressure = knc_pressure

        #: [float] Value of the continuum knudsen for the heatflux computation
        self.knc_heatflux = knc_heatflux

        #: [float] Value of the free-molecular knudsen
        self.knf = knf

        #: [str] Mixture file name
        self.mixture = mixture

        #: [float] Raytrace sphere of influence radius
        self.SoI_rad = SoI_rad

        #: [bool] Whether to recalculate the reference area at each ray tracing step (good for accurate Cd/Cl prediction)
        self.recalculate_Aref = False

        #: [bool] Whether to recalculate the reference length at each ray tracing step (good for high aspect ratio tumbling)
        self.recalculate_Lref = False

class Freestream():
    """ Freestream class

        A class to store the user-defined freestream properties per time iteration
    """

    def __init__(self):
        """__init__."""

        #: [Pa] Value of the freestream Pressure
        self.pressure = None

        #: [float] Value of the freestream Mach number
        self.mach = None

        #: [float] Value of the freestream specific heat ratio
        self.gamma = None
        
        #: [float] Value of the freestream knudsen
        self.knudsen = None

        #: [float] Value of the freestream prandtl  
        self.prandtl = None

        #: [kelvin] Value of the freestream temperature
        self.Temperature = None

        #: [kg/m^3] Value of the freestream density
        self.rho = None

        #: [m/s] Value of the freestream velocity
        self.Velocity = None

        #self.cp = None

        #: [ ?? ] Value of the Gas constant
        self.R = None

        #: [ ?? ]
        self.mfp = None

        #: [ ?? ]
        self.omega = None

        #: [ ?? ]
        self.muEC = None

        #: [ ?? ]
        self.muSu = None 

        #self.kb = 1.38064852e-23  #Boltzmann constant: J/K

        #: [ ?? ]
        self.ninf = 0   # number density

        #: [ ?? ]
        self.percent_gas = 0

        #:[ ?? ]
        self.model = "pymsis" #"NRLMSISE00"

        self.pymsis_update_freq = 24*3600  # update frequency for pyMSIS model in seconds

        self.msis_last_update = 0.0 # last update time for pyMSIS model in seconds

        #: Selection of freestream calculation method (Mutationpp, default = Standard)
        self.method = "Standard"

        #: Necessary for addition of relative velocity to mach number, calculated in aerothermo.py
        self.per_facet_mach = []

        #: [float] Multiplier of density, used for atmospheric variation, assigned by UQ mapping
        self.density_mult = 1.0

class GRAM():

    """ GRAM Class

    A class to store input parameters used to configurea NASA GRAM (Global Reference Atmospheric Model)
    """

    def __init__(self):
        """__init__."""

        # [str] Path to GRAM directory
        self.gramPath = ''

        # [str] Path to SPICE directory
        self.spicePath = ''

        # [float] Scaling factor for atmospheric bounds
        self.MinMaxFactor = 0.0

        # [boolean] (1/0): whether to compute the factor dynamically
        self.ComputeMinMaxFactor  = 1

        # Timestamp for GRAM run (used for date/time-dependent profiles):
        # [int] Month (1–12)
        self.month = 1

        # [int] Day of the month (1–31)
        self.day = 1

        # [int] Year
        self.year = 2000

        # [int] Hour in UTC (0–23)
        self.hour = 0

        # [int] Minute (0–59)
        self.minute = 0

        # [float] Seconds
        self.seconds = 0.0

class Explosion():
    """ Explosion class

    A class to store the user-defined explosion model options
    """
    def __init__(self):
        """__init__."""
        
        # [float] Larger values pull explosion nucleus towards object centroid, helps with fragment robustness 
        self.nucleus_CoG_bias = 0.2

        # [random/heat_flux/temperature/pressure] Select a nucleus point as either a random facet center, or point of max flow property
        self.nucleus_choice = 'random'

        # [int] Compute budget for the voronoi kd-tree optimisation problem to recover an empirical law
        self.voronoi_budget = 0.0

        # [int] Maximum number of attempts at mesh generation before throwing an error, hopefully this will never matter for you
        self.max_mesh_attempts = 30

        # [float] Allowable percentage volume difference between original mesh and generated fragments, setting to zero will disable mesh check
        self.mesh_err_pct = 7.5

        # [nasa/nasa_conservation/AMR/AMR_conservation] Method for calculating fragment velocity post-explosion
        self.vel_method = 'nasa_conservation'

class Uncertainty():
    """Uncertainty."""
    def __init__(self, yaml_path='./Uncertainty/uq_example.yaml', master_seed = 0, n_procs=1):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.

        :param yaml_path: Value for yaml path.
        :type yaml_path: str
        :param master_seed: Value for master seed.
        :type master_seed: Any
        :param n_procs: Integer value for n procs.
        :type n_procs: int"""

        self.yaml = yaml_path
        self.prime_seed = master_seed
        self.n_procs = n_procs
    
    def build_quantities(self, path):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.

        :param path: Value for path.
        :type path: str"""
        if self.outputs=='demise_points': ['Latitude','Longitude','Altitude']
        else: self.outputs = [name.strip() for name in self.outputs.split(',')] 
        
        self.objects = [name.strip() for name in self.objects.split(',')]
        for i_obj, obj in enumerate(self.objects):
            self.stls.append(path+obj)
            self.objects[i_obj] = obj.rsplit( ".", 1 )[ 0 ]
            self.quantities[self.stls[i_obj]] = {output : [] for output in self.outputs}
        filepath = self.qoi_filepath
        if not os.path.exists(filepath):
            with open(filepath,'wb') as file: 
                pickle.dump(self.quantities, file)

class Options():
    """ Options class

        A class that keeps the information of the selected user-defined options for all the disciplinary
        areas and methods required to run the simulation
    """

    def __init__(self, iters = 1, time_step = 0.1, fidelity = 'Low',
                 fenics = False, FE_MPI = False, FE_MPI_cores = 12, FE_verbose = False,
                 case = 'benchmark', E = 68e9, output_folder = 'TITAN_sol', propagator = 'Euler', adapt_propagator=False,
                 assembly_rotation = [], manifold_correction = True, adapt_time_step = False, rerr_tol=1e-3, 
                 num_joints= 0, frame_for_writing = 'W', max_time_step=0.5, save_displacement = False, save_vonMises = False):


        #: [:class:`.Fenics`] Object of class Fenics
        self.fenics = Fenics(fenics)

        #: [:class:`.Dynamics`] Object of class Dynamics
        self.dynamics = Dynamics()
        self.thermal = Thermal()
        self.pato = PATO()
        self.radiation = Radiation()
        self.cfd = CFD()
        self.dsmc = DSMC()
        self.bloom = Bloom()
        self.amg = Amg()

        self.meshing = Meshing()

        self.collision = Collision_options()

        #: [:class:`.Aerothermo`] Object of class Aerothermo
        self.aerothermo = Aerothermo()

        #: [:class:`.Freestream`] Object of class Freestream
        self.freestream = Freestream()

        self.explosion = Explosion()

        self.planet = planet.ModelPlanet("Earth")
        
        self.uncertainty = Uncertainty()

        self.vehicle = None
        
        #: [int] Number of dynamic iterations
        self.iters = iters

        #:[int] Frequency of generating a restart file [per number of iterations]
        self.save_freq = 500

        #:[int] Frequency of generating the output surface solution [per number of iterations]
        self.output_freq = 500

        #:[float] Maximal time between dynamical outputs written to data_smooth.csv (seconds), disabled if 0.0
        self.time_fidelity = 0.0    

        #: [int] Current iteration
        self.current_iter = 0
                
        self.output_folder = output_folder + '/'

        ### self.save_displacement = save_displacement    
        ### self.save_vonMises = save_vonMises
        ### self.num_joints = num_joints

        #: [boolean] Flag to perform structural dynamics
        self.structural_dynamics = False

        #: [str] Fidelity of the aerothermo calculation (Low - Default, High, Hybrid)
        self.fidelity = fidelity

        self.assembly_path = ""

        
    def clean_up_folders(self):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param iters: Value for iters.
:type iters: Any
:param time_step: Value for time step.
:type time_step: Any
:param fidelity: Value for fidelity.
:type fidelity: Any
:param fenics: Value for fenics.
:type fenics: Any
:param FE_MPI: Value for fe mpi.
:type FE_MPI: Any
:param FE_MPI_cores: Value for fe mpi cores.
:type FE_MPI_cores: Any
:param FE_verbose: Value for fe verbose.
:type FE_verbose: Any
:param case: Value for case.
:type case: Any
:param E: Value for e.
:type E: Any
:param output_folder: Value for output folder.
:type output_folder: Any
:param propagator: Value for propagator.
:type propagator: Any
:param adapt_propagator: Value for adapt propagator.
:type adapt_propagator: Any
:param assembly_rotation: Value for assembly rotation.
:type assembly_rotation: Any
:param manifold_correction: Value for manifold correction.
:type manifold_correction: Any
:param adapt_time_step: Value for adapt time step.
:type adapt_time_step: Any
:param rerr_tol: Value for rerr tol.
:type rerr_tol: Any
:param num_joints: Integer value for num joints.
:type num_joints: int
:param frame_for_writing: Value for frame for writing.
:type frame_for_writing: Any
:param max_time_step: Value for max time step.
:type max_time_step: Any
:param save_displacement: Value for save displacement.
:type save_displacement: Any
:param save_vonMises: Value for save vonmises.
:type save_vonMises: Any"""
        """Cleans the simulation output folder specified in the configuration file"""

        if os.path.isdir(self.output_folder):
            shutil.rmtree(self.output_folder)

    def create_output_folders(self):
        """Creates the folder structure to save the soluions"""

        Path(self.output_folder).mkdir(parents=True, exist_ok=True)
        Path(self.output_folder+'/Data/').mkdir(parents=True, exist_ok=True)
        Path(self.output_folder+'/Restart/').mkdir(parents=True, exist_ok=True)
        Path(self.output_folder+'/Surface_solution/').mkdir(parents=True, exist_ok=True)
        Path(self.output_folder+'/Volume/').mkdir(parents=True, exist_ok=True)
        Path(self.output_folder+'/Restart/').mkdir(parents=True, exist_ok=True)
    
        if self.freestream.model.lower() == "gram": 
            Path(self.output_folder+'/GRAM/').mkdir(parents=True, exist_ok=True)

        if self.fidelity.lower() == 'multi' or self.fidelity.lower() == 'high':
            Path(self.output_folder+'/CFD_sol/').mkdir(parents=True, exist_ok=True)
            Path(self.output_folder+'/CFD_Grid/').mkdir(parents=True, exist_ok=True)
            if self.bloom.flag:
                Path(self.output_folder+'/CFD_Grid/Bloom/').mkdir(parents=True, exist_ok=True)
            if self.amg.flag:
                Path(self.output_folder+'/CFD_Grid/Amg/').mkdir(parents=True, exist_ok=True)

            Path(self.output_folder+'/DSMC_sol').mkdir(parents=True, exist_ok=True)
            Path(self.output_folder+'/DSMC_Grid').mkdir(parents=True, exist_ok=True)

    def save_mesh(self,titan):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param titan: TITAN simulation object.
:type titan: object"""
        outfile = open(self.output_folder + '/Restart/'+'Mesh.p','wb')
        recursion_limit = sys.getrecursionlimit()
        try:
            pickle.dump(titan, outfile)
        except:
            print('Mesh saving failed at recursion limit: {}'.format(recursion_limit))
            recursion_limit=int(np.ceil(1.1*recursion_limit))
            sys.setrecursionlimit(recursion_limit)
            pickle.dump(titan, outfile)
            
        outfile.close() 

    def save_state(self, titan, i = 0, CFD = False):
        """Saves the TITAN object state
:param titan: TITAN simulation object.
:type titan: object
:param i: Integer value for i.
:type i: int
:param CFD: Value for cfd.
:type CFD: Any"""

        #titan.high_fidelity_model = None 
        # titan.low_fidelity_model = None 
        
        print("Saving state\n")

        if self.collision.flag:
            for assembly in titan.assembly:
                assembly.collision = None
        if hasattr(titan, 'rk_adapt'):
            titan.rk_params['time'] = titan.time
            titan.rk_params['state'] = titan.rk_adapt.y
            del titan.rk_fun
            del titan.rk_adapt


        for file in [self.output_folder + '/Restart/'+ 'Assembly_State.p',self.output_folder + '/Restart/'+ 'Assembly_State_'+str(i)+'_.p']:
            recursion_limit = sys.getrecursionlimit()
            outfile = open(file,'wb')
            try:
                pickle.dump(titan, outfile)
                is_saved=True
            except:
                print('Saving failed at recursion limit: {}'.format(recursion_limit))
                is_saved=False
                recursion_limit=int(np.ceil(1.1*recursion_limit))
                sys.setrecursionlimit(recursion_limit)
            outfile.close()

        if CFD:
            outfile = open(self.output_folder + '/Restart/'+ 'Assembly_State_CFD_'+str(i)+'.p','wb')
            pickle.dump(titan, outfile)
            outfile.close()

        if self.collision.flag:
            for assembly in titan.assembly: collision.generate_collision_mesh(assembly, self)
            collision.generate_collision_handler(titan, self)

    def read_mesh(self):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:return: Return value.
:rtype: Any"""
        infile = open(self.output_folder + '/Restart/'+ 'Mesh.p','rb')
                
        is_loaded = False
        recursion_limit = sys.getrecursionlimit()
        while not is_loaded:
            try:
                titan = pickle.load(infile)
                is_loaded=True
            except:
                print('Mesh loading failed at recursion limit: {}'.format(recursion_limit))
                is_loaded=False
                recursion_limit=int(np.ceil(1.1*recursion_limit))
                sys.setrecursionlimit(recursion_limit)
        infile.close()

        return titan

    def read_state(self, i = 0):
        """Load last state of the TITAN object
:param i: Integer value for i.
:type i: int
:return: Return value.
:rtype: Any"""

        if self.fidelity.lower() == 'high' and self.cfd.cfd_restart:
            infile = open(self.output_folder + '/Restart/'+ 'Assembly_State_CFD_'+str(i)+'.p','rb')
        else: 
            infile = open(self.output_folder + '/Restart/'+ 'Assembly_State.p','rb')
        recursion_limit = sys.getrecursionlimit()
        try:
            titan = pickle.load(infile)
        except:
            print('Mesh loading failed at recursion limit: {}'.format(recursion_limit))
            recursion_limit=int(np.ceil(1.1*recursion_limit))
            sys.setrecursionlimit(recursion_limit)
            titan = pickle.load(infile)
        infile.close()

        return titan

def get_config_value(configParser, variable, section, field, var_type, list_type = None):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.

    :param configParser: Value for configparser.
    :type configParser: Any
    :param variable: Value for variable.
    :type variable: Any
    :param section: Value for section.
    :type section: Any
    :param field: Value for field.
    :type field: Any
    :param var_type: Value for var type.
    :type var_type: Any
    :param list_type: Value for list type.
    :type list_type: Any
    :return: Return value.
    :rtype: Any"""
    
    if configParser.has_option(section, field):

        if var_type == 'boolean':
            try:        
                variable = configParser.getboolean(section, field)
            except ValueError:
                print(f"Error reading the value of field {field} in section {section}. Returning to default values!")
                pass

        elif var_type == 'int':
            try:        
                variable = configParser.getint(section, field)
            except ValueError:
                print(f"Error reading the value of field {field} in section {section}. Returning to default values!")
                pass

        elif var_type == 'float':
            try:        
                variable = configParser.getfloat(section, field)
            except ValueError:
                print(f"Error reading the value of field {field} in section {section}. Returning to default values!")
                pass

        elif var_type == 'str':
            try:        
                variable = configParser.get(section, field)
            except ValueError:
                print(f"Error reading the value of field {field} in section {section}. Returning to default values!")
                pass

        if var_type == 'custom':
            try:        
                if list_type == 'angle': variable = check_angle(configParser.get(section, field))
                if list_type == 'fidelity': variable = check_fidelity(configParser.get(section, field))
                if list_type == 'connectivity': variable = check_connectivity(configParser.get(section, field))
                if list_type == 'wavelengths': variable = check_wavelengths(configParser.get(section, field))
                if list_type == 'initial_condition':
                    ids, variable = check_initial_condition_array(configParser.get(section, field))
                    return ids, variable
            except ValueError:
                print(f"Error reading the value of field {field} in section {section}. Returning to default values!")
                pass

    return variable

def check_angle(keywords):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.

    :param keywords: Value for keywords.
    :type keywords: Any
    :return: Return value.
    :rtype: Any"""

    angle = float(keywords)
    angle *=np.pi/180.0

    return angle

def check_fidelity(fidelity):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
    
    :param fidelity: Value for fidelity.
    :type fidelity: Any
    :return: Return value.
    :rtype: Any"""
    return fidelity


def check_connectivity(connectivity):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.

    :param connectivity: Value for connectivity.
    :type connectivity: Any
    :return: Return value.
    :rtype: Any"""

    connectivity = connectivity.replace('[','').replace(']','').replace(' ','').split(',')
    connectivity = [int(i) for i in connectivity]
    connectivity = np.array(connectivity)
    connectivity.shape = (-1,3)

    return connectivity

def check_wavelengths(wavelengths):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param wavelengths: Value for wavelengths.
:type wavelengths: Any
:return: Return value.
:rtype: Any"""

    wavelengths = wavelengths.replace('[','').replace(']','').replace(' ','').split(',')
    wavelengths = [float(i) for i in wavelengths]
    wavelengths = np.array(wavelengths)

    return wavelengths

def check_initial_condition_array(initial_condition):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param initial_condition: Value for initial condition.
:type initial_condition: Any
:return: Return value.
:rtype: Any"""
    
    ids = []
    condition = []

    array_cond = initial_condition.replace(' ', '').replace('(', '').replace(')', '').split(';')
    
    for cond in array_cond:
        a = cond.replace('[','').replace(']','').split(':')
        ids.append(int(a[0]))

        condition.append([float(i) for i in a[1].split(',')])

    return np.array(ids), np.array(condition)

def read_trajectory(configParser, frame, planet=None):
    """Read the Trajectory specified in the config file
:param configParser: Value for configparser.
:type configParser: Any
:param frame: Value for frame.
:type frame: Any
:param planet: Value for planet.
:type planet: Any
:return: Return value.
:rtype: Any"""

    trajectory = Trajectory()
    if frame.lower()=='geodetic':
        #<cfg_option> If using geodetic frame, the initial altitude in metres
        trajectory.altitude = get_config_value(configParser, 120000, 'Trajectory', 'Altitude', 'float')
        #<cfg_option> If using geodetic frame, the initial velocity magnitude in metres/second
        trajectory.velocity = get_config_value(configParser, 77000, 'Trajectory', 'Velocity', 'float')
        #<cfg_option> If using geodetic frame, the initial angle between horizon and velocity vector (°)
        trajectory.gamma =    get_config_value(configParser, -1.0, 'Trajectory', 'Flight_path_angle', 'custom', 'angle')
        #<cfg_option> If using geodetic frame, the initial angle between the North vector and velocity vector (°)
        trajectory.chi =      get_config_value(configParser, 90.0, 'Trajectory', 'Heading_angle', 'custom', 'angle')
        #<cfg_option> If using geodetic frame, the initial latitude (°)
        trajectory.latitude = get_config_value(configParser, trajectory.latitude, 'Trajectory', 'Latitude', 'custom', 'angle')
        #<cfg_option> If using geodetic frame, the initial longitude (°)
        trajectory.longitude =get_config_value(configParser, trajectory.longitude, 'Trajectory', 'Longitude', 'custom', 'angle')

    elif frame.lower()=='ecef' or frame.lower()=='eci':
            import pymap3d
            state = get_config_value(configParser, '0,0,0,0,0,0', 'Trajectory', 'State', 'str').split(',')
            state = np.array([float(value) for value in state])

            if frame.lower()=='eci': 

                epoch = get_config_value(configParser, '1970-01-01 00:00:00.00', 'Trajectory', 'Epoch', 'str')
                epoch = dt.datetime.strptime(epoch,'%Y-%m-%d %H:%M:%S.%f')
                state[:3] = pymap3d.eci2ecef(state[0],state[1],state[2],time=epoch)
                rotMatrix = np.transpose([pymap3d.eci2ecef(1,0,0,epoch),
                                           pymap3d.eci2ecef(0,1,0,epoch),
                                           pymap3d.eci2ecef(0,0,1,epoch)])
                state[3:] = rotMatrix @ state[3:] -np.cross([0,0,planet.omega()],state[:3])


            [latitude, longitude, altitude] = pymap3d.ecef2geodetic(state[0], state[1], state[2],
                                                                    ell=pymap3d.Ellipsoid(semimajor_axis = planet.ellipsoid()['a'], 
                                                                                          semiminor_axis = planet.ellipsoid()['b']),
                                                                    deg = False)
            
            [vEast, vNorth, vUp] = pymap3d.uvw2enu(state[3], state[4], state[5], latitude, longitude, deg=False)
            velocity = np.linalg.norm(state[3:])
            gamma = np.arcsin(np.dot(state[:3], state[3:])/(np.linalg.norm(state[:3])*velocity))
            chi = np.arctan2(vEast,vNorth)

            trajectory.altitude  =  altitude
            trajectory.velocity  =  velocity
            trajectory.gamma     =     gamma
            trajectory.chi       =       chi
            trajectory.latitude  =  latitude
            trajectory.longitude = longitude

            print('Converted state vector {}\nInto Geodetic trajectory with... \
                  \nAltitude          | {}km\
                  \nLatitude          | {}°\
                  \nLongitude         | {}°\
                  \nVelocity          | {}km/s\
                  \nFlight Path Angle | {}°\
                  \nHeading Angle     | {}°'.format(
                      state.tolist(),
                      np.round(altitude/1000,4),
                      np.round(latitude*180/np.pi,4),
                      np.round(longitude*180/np.pi,4),
                      np.round(velocity/1000,4),
                      np.round(gamma*180/np.pi,4),
                      np.round(chi*180/np.pi,4),
                  ))
    return trajectory

def read_geometry(configParser, options):
    """Geometry pre-processing

    :param configParser: Config options.
    :type configParser: Any
    :param options: Options or configuration object.
    :type options: Options
    :return: Return value.
    :rtype: Any"""

    #Reads the path to the geometrical files
    #<cfg_option> Path to assembly files
    path = os.path.expandvars(get_config_value(configParser, '$TITAN_PATH/Examples/Geometry/Multibody', 'Assembly', 'Path', 'str'))
    if not path[-1] == '/': path+='/'
    options.assembly_path = path

    #Initialization of the object of class Component_list to store the user-defined compoents
    objects = Component.Component_list()

    #Loops through the user-defined components, checks if they are either Primitives or Joints 
    #and creates the object according to the specified parameters in the config file
    obj_global_ID = 0

    for section in configParser.sections():
        if section == 'Objects':
            for name, value in configParser.items(section):
                value = value.replace('[','').replace(']','').replace(' ','').split(",")
                object_type = [s for s in value if "type=" in s.lower()][0].split("=")[1]
                
                ## Type-Agnostic Object Properties
                try:
                    alpha = float([s for s in value if "alpha=" in s.lower()][0].split("=")[1])
                except:
                    alpha = 1.0

                try: mixture = str([s for s in value if "mixture=" in s.lower()][0].split("=")[1])
                except: mixture = None

                try: 
                    mass_fraction = ([s for s in value if "mass_fraction=" in s.lower()][0].split("=")[1])
                    mass_fraction = [float(mf) for mf in mass_fraction.split(';')]
                except: mass_fraction = None

                try: 
                    species = ([s for s in value if "species=" in s.lower()][0].split("=")[1])
                    species = [sp for sp in species.split(';')]
                except: species = None
                
                object_path = path+[s for s in value if "name=" in s.lower()][0].split("=")[1]
                material= [s for s in value if "material=" in s.lower()][0].split("=")[1]

                try:
                    inner_stl_file = [s for s in value if "inner_stl=" in s.lower()][0].split("=")[1]
                except:
                    inner_stl_file = 'none'

                if inner_stl_file != 'None' and inner_stl_file != 'none':
                    inner_path = path+inner_stl_file
                else:
                    inner_path = ''
                try:
                    trigger_type = [s for s in value if "trigger_type=" in s.lower()][0].split("=")[1]
                    trigger_value = [s for s in value if "trigger_value=" in s.lower()][0].split("=")[1]
                except:
                    trigger_type = ""
                    trigger_value = 0
                try:
                    fenics_bc_id = [s for s in value if "fenics_id=" in s.lower()][0].split("=")[1]
                except:
                    fenics_bc_id = None

                try:
                    temperature = float([s for s in value if "temperature=" in s.lower()][0].split("=")[1])
                except:
                    temperature = 300
                
                bloom = [False, 0, 0, 0]

                try:                        
                    for s in value:
                        if 'bloom' in s.lower():
                            bloom = s.split('=')[1].strip('()').split(';')  
                            bloom = [eval(bloom[0]), float(bloom[1]), float(bloom[2]), float(bloom[3])]              
                except:
                    bloom = [False, 0, 0, 0]              

                if options.pato.flag and bloom[0] == False:
                    print('Need to set up BLOOM if using PATO!'); exit()

                if object_type == 'Primitive':
                    objects.insert_component(filename = object_path, file_type = object_type, inner_stl = inner_path, 
                                             trigger_type = trigger_type, trigger_value = float(trigger_value), 
                                             fenics_bc_id = fenics_bc_id,  material = material, temperature = temperature, 
                                             options = options, global_ID = obj_global_ID, bloom_config = bloom, alpha=alpha, 
                                             mixture=mixture, mass_fractions=mass_fraction, species=species)

                if object_type == 'Joint':
                    objects.insert_component(filename = object_path, file_type = object_type, inner_stl = inner_path,
                                             trigger_type = trigger_type, trigger_value = float(trigger_value), 
                                             fenics_bc_id = fenics_bc_id, material = material, temperature = temperature, 
                                             options = options, global_ID = obj_global_ID, bloom_config = bloom, alpha=alpha)
                
                if object_type == 'Explosive':
                    try:
                        n_fragments = ([s for s in value if "n_fragments=" in s.lower()][0].split("=")[1])
                    except:
                        n_fragments = None
                    
                    try:
                        char_velocity = ([s for s in value if "characteristic_velocity=" in s.lower()][0].split("=")[1])
                    except:
                        char_velocity = None
                    
                    try:
                        energy = ([s for s in value if "energy=" in s.lower()][0].split("=")[1])
                    except:
                        energy = None
                    
                    try:
                        kinetic_factor = ([s for s in value if "kinetic_factor=" in s.lower()][0].split("=")[1])
                    except:
                        kinetic_factor = None

                    try:
                        crack_width = ([s for s in value if "crack_width=" in s.lower()][0].split("=")[1])
                    except:
                        crack_width = None

                    explosive_parameters = [n_fragments, char_velocity, energy, kinetic_factor, crack_width]

                    objects.insert_component(filename = object_path, file_type = object_type, inner_stl = inner_path,
                            trigger_type = trigger_type, trigger_value = float(trigger_value), 
                            fenics_bc_id = fenics_bc_id, material = material, temperature = temperature, 
                            options = options, global_ID = obj_global_ID, bloom_config = bloom, 
                            explosive_parameters = explosive_parameters, alpha = alpha)


                print('bloom:', bloom)
                obj_global_ID += 1


    # Creates a list of the different assemblies, where each assembly is a object with several linked components
    titan = Assembly.AssemblyList(objects.object)
    #<cfg_option> Array specifying list 
    connectivity = get_config_value(configParser, np.array([]), 'Assembly', 'Connectivity', 'custom', 'connectivity')

    # Stores the information regarding the initial attitude of the assemblies
    aoa = get_config_value(configParser, 0.0, 'Assembly', 'Angle_of_attack', 'custom','angle')
    slip = get_config_value(configParser, 0.0, 'Assembly', 'Sideslip', 'custom','angle')
    roll = get_config_value(configParser, 0.0, 'Assembly', 'Roll', 'custom','angle')

    titan.create_assembly(connectivity = connectivity, aoa = aoa, slip = slip, roll = roll, options = options)

    return titan

def read_initial_conditions(titan, options, configParser):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
    :param titan: TITAN simulation object.
    :type titan: object
    :param options: Options or configuration object.
    :type options: Options
    :param configParser: Value for configparser.
    :type configParser: Any"""

    ids, variable = get_config_value(configParser, (None,np.array([0,0,0])), 'Initial Conditions', 'Angular Velocity', 'custom', 'initial_condition')
    if ids != None:
        for i,value in zip(ids,variable):
            titan.assembly[i-1].roll_vel  = value[0]*np.pi/180.0
            titan.assembly[i-1].pitch_vel = value[1]*np.pi/180.0
            titan.assembly[i-1].yaw_vel   = value[2]*np.pi/180.0
    return


def read_config_file(configParser, postprocess = "", emissions = ""):
    """Read the config file
:param configParser: Value for configparser.
:type configParser: Any
:param postprocess: Value for postprocess.
:type postprocess: Any
:param emissions: Value for emissions.
:type emissions: Any
:return: Return value.
:rtype: Any"""

    options = Options()
    
    #Read Options Conditions
    #<cfg_option> Output directory that TITAN writes to
    options.output_folder = get_config_value(configParser, 'TITAN_sol', 'Options', 'output_folder', 'str')
    #<cfg_option> Frequency of iterations to store output for
    options.output_freq     = get_config_value(configParser, 1, 'Options', 'Output_freq', 'int')
    #<cfg_option> Flag to enable verbose debug printouts
    options.verbose = get_config_value(configParser,False, 'Options','Debug_printout','boolean')
    if postprocess: return options, None

    #<cfg_option> Number of iterations to run
    options.iters         = get_config_value(configParser, 1000, 'Options', 'Num_iters', 'int')
    #<cfg_option> Frequency of iterations to save the state of the simulation for
    options.save_freq     = get_config_value(configParser, 1, 'Options', 'Save_freq', 'int')
    #<cfg_option> Flag to load the simulation state from file
    options.load_state    = get_config_value(configParser, False, 'Options', 'Load_state', 'boolean')
    #<cfg_option> Flag to load the mesh from file
    options.load_mesh     = get_config_value(configParser, False, 'Options', 'Load_mesh', 'boolean')
    #<cfg_option> Aerothermo fidelity, can be high/low/switch
    options.fidelity      = get_config_value(configParser, 'low', 'Options', 'Fidelity', 'custom', 'fidelity')
    #<cfg_option> Flag to enable structural dynamics [DEPRECATED]
    options.structural_dynamics  = get_config_value(configParser, False, 'Options', 'Structural_dynamics', 'boolean')

    options.time_counter   = 0
    options.time_fidelity  = 0.0
    #<cfg_option> Flag to enable collision modelling
    options.collision.flag = get_config_value(configParser, False, 'Options', 'Collision', 'boolean')
    #<cfg_option> Name of material.xml file used for the simulation
    options.material_file  = get_config_value(configParser, 'database_material.xml', 'Options', 'Material_file', 'str')
    #<cfg_option> Flag to enable dynamic plotting during the simulation, note this has a noticeable performance cost
    options.dynamic_plots  = get_config_value(configParser, False, 'Options', 'Plot', 'boolean')
    #<cfg_option> If non-zero and using adaptive time-stepping, the frequency at which to report smooth solutions
    options.time_fidelity = get_config_value(configParser, 0.0, 'Options', 'Time_fidelity','float')
    #<cfg_option> Flag to write surface solutions to file, these are required for postprocessing
    options.write_surface_solutions = get_config_value(configParser, True, 'Options','Surface_solutions', 'boolean' )
    #<cfg_option> Flag to write smooth surface solutions if using adaptive time-stepping
    options.write_dense_solutions = get_config_value(configParser, False, 'Options','Dense_solutions', 'boolean' )
    #<cfg_option> Flag to write state in the ECI frame, minor performance cost
    options.write_inertial_output = get_config_value(configParser, False, 'Options','Output_inertial','boolean')
    #<cfg_option> Set as WIND/ECEF/INT to apply that postprocessing frame in-loop according to time_fidelity
    options.postproc_in_loop = get_config_value(configParser, None, 'Options', 'Postprocess_in_loop','str')
    #<cfg_option> Flag to write the mass and temperature of each object of a simulation, can cause formatting issues with output.csv
    options.write_object_properties = get_config_value(configParser, False, 'Options', 'Write_object_properties', 'boolean')
    options.time_counter   = 0


    #Read FENICS options
    if options.structural_dynamics:
        options.fenics.E            = get_config_value(configParser, options.fenics.E, 'FENICS', 'E', 'float')
        options.fenics.FE_MPI       = get_config_value(configParser, options.fenics.FE_MPI, 'FENICS', 'FENICS_MPI', 'boolean')
        options.fenics.FE_MPI_cores = get_config_value(configParser, options.fenics.FE_MPI_cores, 'FENICS', 'FENICS_cores', 'int')
        options.fenics.FE_verbose   = get_config_value(configParser, options.fenics.FE_verbose, 'FENICS', 'FENICS_verbose', 'boolean')
        options.fenics.FE_freq      = get_config_value(configParser, options.fenics.FE_freq, 'FENICS', 'FENICS_freq', 'int')

    #Read Dynamics options
    options.dynamics.time = 0
    #<cfg_option> Time-step if using non-adaptive dynamics
    options.dynamics.time_step  = get_config_value(configParser, 0.1, 'Time', 'Time_step', 'float')
    #<cfg_option> Dynamics propagator to use, set as help to see all options
    options.dynamics.propagator = get_config_value(configParser, 'help', 'Time', 'Time_integration', 'str')

    if options.dynamics.propagator=='help':
        options.dynamics.propagator = get_config_value(configParser, options.dynamics.propagator, 'Time', 'Propagator', 'str')
        if options.dynamics.propagator=='help':
            print(options.dynamics.prop_warning)
            options.dynamics.propagator='euler'
    
    options.dynamics.prop_func =  propagation.get_integrator_func(options,options.dynamics.propagator.lower())
    #<cfg_option>  If using adaptive time-stepping, maximal time-step to take
    options.dynamics.dt_max = get_config_value(configParser, 10*options.dynamics.time_step, 'Time', 'Adaptive_dt_max', 'float')
    #<cfg_option>  Alternate end condition if using adaptive dynamics, set arbitrarily hight to disable
    options.dynamics.t_end = get_config_value(configParser, 1e16, 'Time', 'Adaptive_end_time', 'float')
    #<cfg_option> Initial step to use for adaptive dynamics, if in doubt set very low
    options.dynamics.dt_initial = get_config_value(configParser, 0.1*options.dynamics.time_step, 'Time', 'Adaptive_dt_init', 'float')
    #<cfg_option> Flag to propagate individual component mass and temperature as state variables
    options.dynamics.augmented_state = get_config_value(configParser, True, 'Time', 'Augmented_state', 'boolean')

    if not (options.dynamics.propagator=='RK23' or options.dynamics.propagator=='RK45' or options.dynamics.propagator=='DOP853'):
        options.time_fidelity = 0.0
    if 'adapt' in options.dynamics.propagator.lower():
        options.dynamics.acceleration_threshold = get_config_value(configParser, 0.05, 'Time', 'Spin_threshold', 'float')
        options.dynamics.tumbling_criterion = get_config_value(configParser, 0.0, 'Time', 'Tumble_threshold', 'float')

    #<cfg_option> Flag to include a damping term based upon instantaneous angular velocity
    options.dynamics.per_facet_flow = get_config_value(configParser, False, 'Time', 'Rotation_damping', 'boolean')

    # Debug adaptive timestepping options
    #<cfg_option> Cull fragments with Mach numbers below this value
    options.dynamics.ignore_mach = get_config_value(configParser, 0.0, 'Time','Debug_mach_cull','float')
    #<cfg_option> Cull fragments with mass below this value
    options.dynamics.ignore_mass = get_config_value(configParser, 0.0, 'Time','Debug_mass_cull','float')
    #<cfg_option> Cull fragments with filenames in this comma-separated list
    options.dynamics.ignore_obj  = get_config_value(configParser, 'list,of,components','Time','Debug_obj_cull', 'str')
    options.dynamics.ignore_obj = [ignore.strip() for ignore in options.dynamics.ignore_obj.split(',')]
    
    #Read Thermal options
    #<cfg_option> Flag to enable ablation
    options.thermal.ablation       = get_config_value(configParser, False, 'Thermal', 'Ablation', 'boolean')
    if options.thermal.ablation:
        #<cfg_option> Ablation mode, either 0D/PATO/Byproducts/Tetra
        options.thermal.ablation_mode  = get_config_value(configParser, '0D',  'Thermal', 'Ablation_mode', 'str')
        options.thermal.ablation_mode = options.thermal.ablation_mode.lower()
        #<cfg_option> Time frequency at which to resolve the thermal model, if not using augmented state, note can only resolve at the same cadence as dynamics or slower
        options.thermal.time_fidelity  = get_config_value(configParser, 0.1,'Thermal', 'Time_fidelity','float')
        if (options.thermal.ablation_mode == "pato"):
            options.pato.flag = True
            #<cfg_option> PATO thermal boundary condition, can be fixed/qconv/ablation  
            options.pato.Ta_bc  = get_config_value(configParser, 'qconv',  'PATO', 'PATO_mode', 'str')
            options.pato.Ta_bc = options.pato.Ta_bc.lower()
            #<cfg_option> Number of substeps to do for each PATO sim
            options.pato.substeps = get_config_value(configParser, 100, 'PATO', 'Substeps', 'int')
            #<cfg_option> Number of cores to run the PATO simulation on, must be at least 2
            options.pato.n_cores = get_config_value(configParser, 6, 'PATO', 'N_cores', 'int')
            #<cfg_option> Fraction of the melted material that is stripped away
            options.pato.fstrip = get_config_value(configParser, 1, 'PATO', 'fStrip', 'float')
            if options.pato.n_cores < 2: print('Error: PATO run on 2 cores minimum.'); exit()
            #<cfg_option> Flag to enable inter-object conduction, current very experimental
            options.pato.conduction_flag = get_config_value(configParser, False, 'PATO', 'Conduction_objects', 'boolean')
            #<cfg_option> Flag to compute particle emissions
            options.radiation.particle_emissions  = get_config_value(configParser, False,  'Radiation', 'Particle_emissions', 'boolean')

            if options.pato.conduction_flag and (options.dynamics.time_step != options.pato.substeps):
                print("If modelling conduction between objects, time-step in TITAN and PATO must be the same."); exit()  

        elif options.thermal.ablation_mode == "byproducts":
           
            #options.thermal.volume_method = get_config_value(configParser, options.thermal.volume_method,'Thermal', 'Ablation_volume','str')
            #<cfg_option> If using byproducts, the mass fraction cutoff to consider neglible 
            options.thermal.mf_cutoff = get_config_value(configParser, 1e-10, 'Thermal','Mass_fraction_cutoff', 'float')
            #<cfg_option> If using byproducts, the excess air ratio for the mixture computation, 
            options.thermal.excess_mult = get_config_value(configParser, 2.5, 'Thermal','Excess_multiplier', 'float')
        #<cfg_option> Flag to compute spectral emissions
        options.radiation.spectral               = get_config_value(configParser, False, 'Radiation', 'Spectral_emissions', 'boolean')

        if(options.radiation.spectral):
            #<cfg_option> Frequency to compute spectral emissions
            options.radiation.spectral_freq      = get_config_value(configParser, 10000, 'Radiation', 'Frequency', 'int')
            #<cfg_option> Flag to compute particle emissions
            options.radiation.particle_emissions = get_config_value(configParser, False, 'Radiation', 'Particle_emissions', 'boolean')
            #<cfg_option> Phi parameter
            options.radiation.phi                = get_config_value(configParser, 0, 'Radiation', 'Phi', 'custom', 'angle')
            #<cfg_option> Theta parameter
            options.radiation.theta              = get_config_value(configParser, 0, 'Radiation', 'Theta', 'custom', 'angle')
            #<cfg_option> Comma separated list of wavelengths
            options.radiation.wavelengths        = get_config_value(configParser, '[0,]', 'Radiation', 'Wavelengths', 'custom', 'wavelengths')
            options.radiation.wavelengths = [float(lam) for lam in options.radiation.wavelengths.strip('[]').split(',')]
    if emissions: return options, None


    #Read Low-fidelity aerothermo options
    #<cfg_option> Heat flux computation model, Van-Driest, SCARAB, Fay-Riddell for fully, partially and non-catalytic and Sutton-Graves (vd/sc/fr/fr_noncat/fr_parcat/sg)
    options.aerothermo.heat_model = get_config_value(configParser, 'vd', 'Aerothermo', 'Heat_model', 'str')
    #<cfg_option> Calculate velocity gradient according to the following method, (fr/linnel/newton/stokes/olivier)
    options.aerothermo.vel_grad   = get_config_value(configParser, 'fr', 'Aerothermo', 'Vel_grad', 'str')
    #<cfg_option> Calculate shock standoff according to the following method, (Freeman/Billig/Lobb/Serbin/Probstein)
    options.aerothermo.standoff   = get_config_value(configParser, 'freeman', 'Aerothermo', 'Standoff', 'str')
    #<cfg_option> Can define per-material Catalicity_rate in the material file, otherwise a constant value, (constant/material)
    options.aerothermo.cat_method = get_config_value(configParser, 'constant', 'Aerothermo', 'Catalicity_method', 'str')
    #<cfg_option> Recombinative efficiency wall if Catalicity_method is constant (0-1)
    options.aerothermo.cat_rate   = get_config_value(configParser, 1.0, 'Aerothermo', 'Catalicity_rate', 'float')
    #<cfg_option> If >0 recursively subdivide mesh tris n times before calculating aero properties for increased accuracy
    options.aerothermo.subdivision_triangle = get_config_value(configParser, 0, 'Aerothermo', 'Level_division', 'int')
    #<cfg_option> mutation++ mixture to use
    options.aerothermo.mixture = get_config_value(configParser, 'air5', 'Aerothermo', 'Mixture', 'str')
    #<cfg_option> Sphere-of-Influence radius to generate groups with, should be at least as large as the largest fragment
    options.aerothermo.SoI_rad = get_config_value(configParser, 10.0, 'Aerothermo', 'SoI_rad', 'float')
    #<cfg_option> Continuum heat flux threshold, might need to be tuned to ensure smooth transition for small objects
    options.aerothermo.knc_heatflux = get_config_value(configParser, 5E-3, 'Aerothermo', 'Continuum_limit', 'float')
    #<cfg_option> Multiplicative factor of freestream density 
    options.freestream.density_mult = get_config_value(configParser, 1.0, 'Aerothermo', 'Density_mult', 'float')
    #<cfg_option> Multiplicative factor of coefficient of pressure
    options.aerothermo.CP_mult = get_config_value(configParser, 1.0, 'Aerothermo', 'CP_mult', 'float')
    #<cfg_option> Multiplicative factor of shear coefficient
    options.aerothermo.CTau_mult = get_config_value(configParser, 1.0, 'Aerothermo', 'CTau_mult', 'float')
    #<cfg_option> Multiplicative factor of heat flux
    options.aerothermo.CH_mult = get_config_value(configParser, 1.0, 'Aerothermo', 'CH_mult', 'float')
    #<cfg_option> Flag to recalculate reference area every flow solve, gives better coefficient predictions
    options.aerothermo.recalculate_Aref = get_config_value(configParser, False, 'Aerothermo', 'Update_reference_area', 'boolean')
    #<cfg_option> Flag to recalculate reference length every flow solve, use on high aspect ratio tumbling objects
    options.aerothermo.recalculate_Lref = get_config_value(configParser, False, 'Aerothermo', 'Update_reference_length', 'boolean')
    
    
    #Read meshing options
    #<cfg_option> CFD farfield mesh size
    options.meshing.far_size  = get_config_value(configParser, 0.5, 'Mesh', 'Far_size', 'float')
    #<cfg_option> CFD surface mesh size, if surface mesh is higher resolution it will be used instead
    options.meshing.surf_size = get_config_value(configParser, 100, 'Mesh', 'Surf_size', 'float')
    #<cfg_option> Mesh pickling recursion limit, set higher if you get "Mesh saving failed at recursion limit" a lot
    options.meshing.recursion = get_config_value(configParser, 1000, 'Mesh', 'Recursion_limit', 'int')
    sys.setrecursionlimit(options.meshing.recursion)

    #Read Freestream options
    #<cfg_option> Atmospheric model can be NRLMSISE00/GRAM/pymsis/pymsis_online
    options.freestream.model =  get_config_value(configParser, 'pymsis', 'Freestream', 'Model', 'str')
    #<cfg_option> Freestream mixture method, either Standard/Mutationpp
    options.freestream.method =  get_config_value(configParser, 'Mutationpp', 'Freestream', 'Method', 'str')

    if options.freestream.model.lower() == "gram":
        options.gram = GRAM()
        #<cfg_option> Path to GRAM directory
        options.gram.gramPath = get_config_value(configParser, '$TITAN_PATH/Executables/GRAM', 'GRAM', 'GRAM_Path', 'str')
        #<cfg_option> Path to SPICE directory
        options.gram.spicePath = get_config_value(configParser, '$TITAN_PATH/Executables/SPICE', 'GRAM', 'SPICE_Path', 'str') 
        #<cfg_option> Scaling factor for atmospheric bounds
        options.gram.MinMaxFactor = get_config_value(configParser, '0.0', 'GRAM', 'MinMaxFactor', 'str')
        #<cfg_option> Whether to compute the factor dynamically, 0/1
        options.gram.ComputeMinMaxFactor = get_config_value(configParser, '1', 'GRAM', 'ComputeMinMaxFactor', 'str')

    #Read Planet
    #<cfg_option> Which planet to simulate, note planets other than Earth are experimental
    options.planet = planet.ModelPlanet(get_config_value(configParser, 'Earth', 'Model', 'Planet', 'str'))

    #Read Vehicle
    #<cfg_option> Flag to use a user-specified vehicle instead of a simulated assembly of components
    vehicleFlag = get_config_value(configParser, False, 'Model', 'Vehicle', 'boolean')
    if vehicleFlag:
        options.vehicle = vehicle.ModelVehicle()
        #<cfg_option> Mass if using a vehicle
        options.vehicle.mass = get_config_value(configParser, 0, 'Vehicle', 'Mass', 'float')
        #<cfg_option> Reference area if using a vehicle
        options.vehicle.Aref = get_config_value(configParser, 0, 'Vehicle', 'Area_reference', 'float')
        #<cfg_option> Nose radius if using a vehicle
        options.vehicle.noseRadius = get_config_value(configParser, 0, 'Vehicle', 'Nose_radius', 'float')

    #Reads a optional Drag model for the vehicle
    #<cfg_option> Flag to set a drag model for the vehicle
    dragFlag = get_config_value(configParser, False, 'Model', 'Drag_model', 'boolean')
    if dragFlag:
        #<cfg_option> Path to drag .csv file if using a drag model, should provide Mach vs CD as a LUT, see example
        dragFile = get_config_value(configParser,"", 'Vehicle', 'Drag_file', 'str')
        if not dragFile:
            raise Exception("A drag file needs to be specified")
        else:
            options.vehicle.Cd = drag_model.read_csv(dragFile)

    if options.fidelity:

        #Read DSMC conditions
        #<cfg_option> Operational mode of SPARTA in TITAN (either manual or automatic) (lets the user perform the SPARTA simulation offline if manual) and provide the solution file back to TITAN to proceed with the re-entry simulation
        options.dsmc.mode         = get_config_value(configParser, 'automatic', 'SPARTA', 'Mode', 'str')
        #<cfg_option> Number of cores used per simulation
        options.dsmc.cores        = get_config_value(configParser, 4, 'SPARTA', 'Num_cores', 'int')
        #<cfg_option> Number of particles per cell
        options.dsmc.ppc          = get_config_value(configParser, 15, 'SPARTA', 'PPC', 'int')
        #<cfg_option> Accommodation coefficient
        options.dsmc.acc          = get_config_value(configParser, 1.0, 'SPARTA', 'ACC', 'float')
        #<cfg_option> Number of iterations to carry out grid adaptation
        options.dsmc.run_adapt    = get_config_value(configParser, 1, 'SPARTA', 'Adapt_iters', 'int')
        #<cfg_option> Number of iterations to run to reach steady state (post-adaptation)
        options.dsmc.run_unsteady = get_config_value(configParser, 1, 'SPARTA', 'Unsteady_iters', 'int')
        #<cfg_option> Number of iterations to run for sampling (post-unsteady)
        options.dsmc.run_sample   = get_config_value(configParser, 1, 'SPARTA', 'Sample_iters', 'int')
        #<cfg_option> Frequency (in timesteps) of logging statistics output in logfile
        options.dsmc.stats_freq   = get_config_value(configParser, 1, 'SPARTA', 'Stats_freq', 'int')
        #<cfg_option> Frequency of measurements, cadence to log values
        options.dsmc.Nevery       = get_config_value(configParser, 1, 'SPARTA', 'Nevery', 'int')
        #<cfg_option> Frequency of measurements, number of repetitions to do
        options.dsmc.Nrepeat      = get_config_value(configParser, 1, 'SPARTA', 'Nrepeat', 'int')
        #<cfg_option> Frequency of measurements, number of iterations to adapt on
        options.dsmc.Nadapt       = get_config_value(configParser, 100, 'SPARTA', 'Nadapt', 'int')
        #<cfg_option> Frequency of measurements, total to log
        options.dsmc.Ntotal       = get_config_value(configParser, 10, 'SPARTA', 'Ntotal', 'int')
        #<cfg_option> Choose whether to write restart file during simulation (2 writes performed by default)
        options.dsmc.write_restart = get_config_value(configParser, False, 'SPARTA', 'Write_Restart', 'boolean')
        #<cfg_option> Choose whether to write grid results to file during simulation
        options.dsmc.grid_results  = get_config_value(configParser, False, 'SPARTA', 'Grid_Results', 'boolean')
        #<cfg_option> Path of the paraview conda environment 
        options.dsmc.paraview_conda_path    = get_config_value(configParser, ' ', 'SPARTA', 'Conda_Env_Path', 'str')
        assert options.dsmc.Ntotal % options.dsmc.Nevery ==0 and options.dsmc.Ntotal>options.dsmc.Nevery,\
            'SPARTA Setup error! Ntotal ({}) must be a multiple of Nevery ({})'.format(options.dsmc.Ntotal, options.dsmc.Nevery)
        assert options.dsmc.Nadapt>90, 'SPARTA Setup error! Nadapt({}) must be greater than 90'.format(options.dsmc.Nadapt)
        #Read SU2 conditions
        
        #<cfg_option> SU2 CFD Solver to use
        options.cfd.solver =      get_config_value(configParser, 'NAVIER_STOKES', 'SU2', 'Solver', 'str')
        #<cfg_option> SU2 Convective method to use
        options.cfd.conv_method = get_config_value(configParser, 'AUSM', 'SU2', 'Conv_method', 'str')
        #<cfg_option> Number of flow solve/adaptation loops to do
        options.cfd.adapt_iter =  get_config_value(configParser, 2, 'SU2', 'Adapt_iter', 'int')
        #<cfg_option> Number of processes to use for SU2 simulation
        options.cfd.cores =       get_config_value(configParser, 1, 'SU2', 'Num_cores', 'int')
        #<cfg_option> Maximum number of CFD iterations
        options.cfd.iters =       get_config_value(configParser, 1, 'SU2', 'Num_iters', 'int')
        #<cfg_option> Flag to use Monotonic Upwind Scheme for Conservation Laws (MUSCL) Either YES or NO
        options.cfd.muscl =       get_config_value(configParser, 'NO', 'SU2', 'Muscl', 'str')
        #<cfg_option> Courant-Friedrichs-Levy Number (CFL)
        options.cfd.cfl =         get_config_value(configParser, 0.5, 'SU2', 'Cfl', 'float')
        #<cfg_option> Flag to load an SU2 simulation from a restart file
        options.cfd.cfd_restart =     get_config_value(configParser, False, 'SU2', 'Restart', 'boolean')
        #<cfg_option> Iteration of adaptated grid to be used at restart of a CFD simulation
        options.cfd.restart_grid=     get_config_value(configParser, 0, 'SU2', 'Restart_grid', 'int')
        #<cfg_option> TITAN iteration to be used for the restart of a CFD simulation
        options.cfd.restart_iter=     get_config_value(configParser, 0, 'SU2', 'TITAN_iter', 'int')        

        #Read Bloom conditions
        #<cfg_option> Flag to enable boundary layer inflation, requires the BLOOM executable
        options.bloom.flag =        get_config_value(configParser, False, 'Bloom', 'Flag', 'boolean')
        #<cfg_option> Number of inflation layers
        options.bloom.layers =      get_config_value(configParser, 20, 'Bloom', 'Layers', 'int')
        #<cfg_option> Initial layer spacing (m)
        options.bloom.spacing =     get_config_value(configParser, 0.0006, 'Bloom', 'Spacing', 'float')
        #<cfg_option> Exponential growth rate of layer thickness
        options.bloom.growth_rate = get_config_value(configParser,options.bloom.growth_rate,'Bloom', 'Growth_Rate', 'float')

        #Read AMG conditions
        #<cfg_option> Flag value indicating the use of Bloom to adapt the mesh
        options.amg.flag = get_config_value(configParser, False, 'AMG', 'Flag', 'boolean')
        #<cfg_option> Value of the p-norm (options - 1, 2, 4).
        options.amg.p = get_config_value(configParser, 4, 'AMG', 'P', 'int')
        #<cfg_option> Value of the complex number for mesh adaptation, a higher complex number increases the size of the vertex
        options.amg.c = get_config_value(configParser, 100000, 'AMG', 'C', 'int')
        #<cfg_option> Name of the sensor field to be used in the adaptation
        options.amg.sensor = get_config_value(configParser,'Mach','AMG', 'Sensor', 'str')

    if options.collision.flag:
        #<cfg_option_disabled> Number of iterations after simulation to run the collision model for, set as zero to run whenever necessary
        options.collision.post_fragmentation_iters = get_config_value(configParser, options.collision.post_fragmentation_iters, 'Collision', 'Post_fragmentation_iters', 'int')
        #<cfg_option> Time step for post-fragmentation, deprecated in favor of ToI stepping
        options.collision.post_fragmentation_timestep = get_config_value(configParser, options.collision.post_fragmentation_timestep, 'Collision', 'Post_fragmentation_timestep', 'float')
        #<cfg_option> Maximal allowable intersection distance between rigid bodies
        options.collision.max_depth = get_config_value(configParser, 1e-6, 'Collision', 'Max_depth', 'float')
        #<cfg_option> Inflate collision mesh by this value in metres, to ensure more robust collisions for thin objects
        options.collision.mesh_factor = get_config_value(configParser, 1e-3, 'Collision', 'Mesh_factor', 'float')
        #<cfg_option> Coefficient of restitution
        options.collision.elastic_factor = get_config_value(configParser, 1, 'Collision', 'Elastic_factor', 'float')
        #<cfg_option> Switch to the legacy collision model, with no stabilisation or multi-contact collisions
        options.collision.use_legacy = get_config_value(configParser, False, 'Collision', 'Legacy', 'boolean')
        #<cfg_option> Type of collision stabilisation to use, split impulse or Baumgarte, either split/baumgarte/none 
        options.collision.stabilisation = get_config_value(configParser, 'split', 'Collision', 'Stabilisation_mode', 'str')
        #<cfg_option> Non-dimensional relaxation period for Split Impulse or Baumgarte, higher values are more aggressive in ensuring non-intersection but can impact simulation stability
        options.collision.relax_period = get_config_value(configParser, 0.2, 'Collision', 'Period_of_relaxation', 'float')
        #<cfg_option> "Slop" distance used in stabilisation before applying corrections
        options.collision.slop = get_config_value(configParser, 1e-6, 'Collision', 'Stabilisation_slop', 'float')


    if configParser.has_section('Explosion'):
        #<cfg_option> Method of assigning velocity to post-explosion fragments, NASA/NASA_conservation/AMR/AMR_conservation
        options.explosion.vel_method        = get_config_value(configParser, 'NASA_conservation', 'Explosion', 'Velocity_method', 'str')
        #<cfg_option> Computational budget for optimising voronoi seed locations, leave as 0.0 to use pre-computed weights
        options.explosion.voronoi_budget    = get_config_value(configParser, 0.0, 'Explosion', 'Voronoi_compute_budget', 'float')
        #<cfg_option> Bias the explosion nucleus toward component CoM, 1.0 -> nucleus at CoM, 0.0 - > nucleus at selection location
        options.explosion.nucleus_CoG_bias  = get_config_value(configParser, 0.1, 'Explosion', 'Nucleus_CoG_bias', 'float')
        #<cfg_option> Method of selecting nucleus explosion based upon maximal field property, can be random/heat_flux/temperature/pressure
        options.explosion.nucleus_choice    = get_config_value(configParser, 'random', 'Explosion', 'Nucleus_choice_method', 'str')
        #<cfg_option> Maximal number of attempts to mesh fragments before throwing an exception
        options.explosion.max_mesh_attempts = get_config_value(configParser, 30, 'Explosion', 'Max_mesh_attempts', 'int')
        #<cfg_option> Error percentage threshold in volume conservation between original geometry and total fragment volume
        options.explosion.mesh_err_pct      = get_config_value(configParser, 10.0, 'Explosion', 'Mesh_error_threshold', 'float')
    
    if configParser.has_section('Uncertainty'):
        #<cfg_option> Number of processes to use for UQ propagation
        options.uncertainty.n_procs = get_config_value(configParser, 1, 'Uncertainty', 'Num_cores', 'int')
        #<cfg_option> Campaign seed used as base RNG source for UQ campaign, repeat runs with the same seed will give identical results
        options.uncertainty.prime_seed = get_config_value(configParser, 0, 'Uncertainty', 'Seed', 'int')
        #<cfg_option> Path to uncertainty .yaml file specifying distributions and uncertain parameters
        options.uncertainty.yaml = get_config_value(configParser, options.uncertainty.yaml, 'Uncertainty', 'Yaml_path', 'str')

    
    output.options_information(options)

    if options.load_mesh != True and options.load_state != True:
        options.clean_up_folders()

    options.create_output_folders()

    if options.load_state:
        titan = options.read_state()

    else:
        #Read the initial trajectory details
        #<cfg_option> Frame in which initial conditions are specified, either Geodetic/ECEF/ECI
        options.dynamics.trajectory_frame = get_config_value(configParser, 'Geodetic', 'Trajectory', 'Frame', 'str')
        #<cfg_option> Datum time of simulation start, leave unspecified to use system time at simulation start
        options.dynamics.trajectory_epoch = get_config_value(configParser, '2025-11-19 12:00:00.00', 'Trajectory', 'Epoch', 'str')
        #<cfg_option> Comma separated vector defining position-velocity state in metres in the trajectory frame (i.e. ECI/ECEF)
        options.dynamics.trajectory_state = get_config_value(configParser, '6498000,0,0,0,77000,0', 'Trajectory', 'State', 'str')

        options.dynamics.trajectory_state = np.array([float(value) for value in options.dynamics.trajectory_state.strip('[]').split(',')])
        trajectory = read_trajectory(configParser, options.dynamics.trajectory_frame, options.planet)

        if options.load_mesh:
            titan = options.read_mesh()

        else:
            #Reads the user-defined geometries, properties and connectivity
            #to generate an assembly. The information is stored in the titan object
            titan = read_geometry(configParser, options)
            #Generate the volume mesh and compute the inertial properties
            for assembly in titan.assembly:
                assembly.generate_inner_domain(write = options.pato.flag, output_folder = options.output_folder)
                assembly.compute_mass_properties()
                if options.pato.flag:
                    for obj in assembly.objects:
                        if obj.pato.flag:
                            print('blooming name:', obj.name)
                            GMSH.generate_PATO_domain(obj, output_folder = options.output_folder)                          
                            bloom.generate_PATO_mesh(options, obj.global_ID, bloom = obj.bloom)
                            pato.initialize(options, obj)

                    #for each object, define connectivity to connected objects for heat conduction between objects
                    pato.identify_object_connections(assembly)
                    
            options.save_mesh(titan)
        
        #Reads the Initial pitch/yaw/roll 
        read_initial_conditions(titan, options, configParser)

        #Computes the quaternion and cartesian for the initial position
        for assembly in titan.assembly:
            assembly.trajectory = copy.deepcopy(trajectory)
            dynamics.compute_quaternion(assembly)
            dynamics.compute_cartesian(assembly, options)
            
        options.save_state(titan)
        output.generate_volume(titan = titan, options = options)

    if options.collision.flag:
        for assembly in titan.assembly: collision.generate_collision_mesh(assembly, options)
        collision.generate_collision_handler(titan, options)
    if options.time_fidelity>0.0: titan.last_output_time=titan.time
    ### if options.FENICS:
    ###     fenics = TITAN.FENICS()
    ### else:
    ###     fenics = None


    if not options.dynamics.trajectory_epoch=='1970-01-01 00:00:00.00':
        titan.epoch = dt.datetime.strptime(options.dynamics.trajectory_epoch, '%Y-%m-%d %H:%M:%S.%f')
    else: titan.epoch = dt.datetime.now()
    titan.epoch += dt.timedelta(seconds=titan.time)
    if options.freestream.model.lower() == 'gram':
        options.gram.year = titan.epoch.year
        options.gram.month = titan.epoch.month
        options.gram.day = titan.epoch.day
        options.gram.hour = titan.epoch.hour
        options.gram.minute = titan.epoch.minute
        options.gram.seconds = titan.epoch.second


    if options.freestream.model.lower() == "pymsis": 
        from ..Freestream.atmosphere import create_msis_atmosphere
        create_msis_atmosphere(titan, options)

    return options, titan
