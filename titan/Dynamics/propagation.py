"""propagation module."""
import os
from ..Dynamics import dynamics, frames, collision
from ..Dynamics.global_collisions import global_collision_physics
from ..Dynamics.quaternion_operations import *
from ..Aerothermo import aerothermo
from ..Forces import forces
from ..Thermal import thermal
import pymap3d
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot
from scipy.special import erf
from scipy import integrate
from scipy.stats import uniform_direction
from functools import partial
from ..Output import output
from warnings import warn
from copy import copy, deepcopy
#from messaging import messenger
## Current implented integrators (define in cfg under [Time] as Time_integration='')...

## Constant time-step methods  
## - euler  : Euler method
## - bwd    : Backward difference, using information from 1 previous time step (2nd order)
## - AB[N]  : Adams-Bashford Nth order for N = 2-5 (AB2,...,AB5), using information from N-1 previous time step(s)
## - RK[N]  : Runge-Kutte Nth order for N = 2-5 (RK2,...,RK5), using information from N flow solves per time step

## Adaptive time-step methods (via scipy.integrate)
## - RK23   : Time stepping according to 3rd order Runge-Kutta with 2nd order error control
## - RK45   : Time stepping according to 5th order Runge-Kutta with 4th order error control
## - DOP853 : The DOP8(5,3) adaptive algorithm 
## See docs.scipy.org/doc/scipy/reference/integrate.html for more info

## NB: All current methods are explicit

def propagate(titan, options):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
    :param titan: TITAN simulation object.
    :type titan: object
    :param options: Options or configuration object.
    :type options: Options
"""
    # Main propagator function, updates the state of all assemblies according to...
    #  a 13-D state vector of form [Position(x/y/z),Velocity(u/v/w),Quaternion(w/i/j/k),Angular velocity(roll_vel,pitch_vel,yaw_vel)]
    #  a propagator specified by options.dynamics.propagator

    if options.collision.flag and len(titan.assembly)>1:
        has_collided, _, col_data = collision.update_and_check(titan, options, 0)
        if has_collided:
            # if titan.collision_data is None: 
            titan.collision_data = col_data
            
            if not options.collision.use_legacy:
                global_collision_physics(titan, options, correction_method=options.collision.stabilisation, recurse=0)
            else:
                collision.collision_physics(titan, options)

    # If we go to switch.py or su2.py, Because we call deepcopy() function, we need to rebuild
    #the collision mesh
    if options.collision.flag and options.fidelity.lower() in ['multi','high']:
        for assembly in titan.assembly: collision.generate_collision_mesh(assembly, options)
        collision.generate_collision_handler(titan, options)

    # Retrieve state vectors from each assembly object...
    current_state_vectors, state_vectors_prior, derivatives_prior = collect_state_vectors(titan, options)

    time_step = options.dynamics.time_step if not hasattr(titan,'rk_adapt') else options.dynamics.dt_max
    if options.collision.flag and len(titan.assembly)>1 and np.any(np.array([len(group) for group in titan.groups])>1):
        #Check collision for future time intervals with respect to current time-step velocity
        minLref = np.min([_assembly.Lref for _assembly in titan.assembly])
        time_step = collision.compute_time_resolution(titan, options, minLref)
        if hasattr(titan, 'body_length_dt'): 
            time_step = copy(titan.body_length_dt)
            del titan.body_length_dt
        time_to_impact = collision.find_ToI_timestep(titan, options, time_step)
        time_step = time_to_impact
    
    
    for _assembly in titan.assembly: 
        _assembly.prev_surf_data = deepcopy(output.create_surface_solution(_assembly, options).cell_data)

    # Propagate according to propagator function...
    new_state_vectors, new_derivs = options.dynamics.prop_func(current_state_vectors,
                                                               state_vectors_prior,
                                                               derivatives_prior,
                                                               time_step,
                                                               titan,

                                                               options)
    # Update prior derivatives
    if new_derivs is not None: append_derivatives(titan,options,new_derivs)

    # Total angular distance (unmodded) is useful for 6DoF propagation stability analysis
    angle_names = ['roll','pitch','yaw']
    for _assembly in titan.assembly:
        if not hasattr(_assembly,'unmodded_angles'): 
            _assembly.unmodded_angles  = np.array([getattr(_assembly,angle) for angle in angle_names])

    # Writes the output data
    # Increment time step
    if hasattr(titan,'rk_params'): time_step = titan.delta_t
    else: titan.delta_t = time_step
    if options.thermal.ablation_mode=='byproducts' and options.dynamics.augmented_state: 
        for _assembly in titan.assembly: 
            if np.any(_assembly.mDotMelt<0):
                if hasattr(titan,'rk_params'): options.dynamics.dt_max= 0.01
                print('Beginning mix')
                _assembly.byproducts.mix_excess(_assembly, options, delta_t=titan.delta_t)
            else:
                for speci in _assembly.byproducts.species:
                    _assembly.byproducts.rho[speci] = np.zeros_like(_assembly.byproducts.column_height_mix)
                    _assembly.byproducts.mf[speci] = np.zeros_like(_assembly.byproducts.column_height_mix)
                    _assembly.byproducts.mass[speci] = np.zeros_like(_assembly.byproducts.column_height_mix)
                    _assembly.byproducts.emission[speci] = np.zeros_like(_assembly.byproducts.column_height_mix)
    output.write_output_data(titan = titan, options = options)
    if options.time_fidelity>0.0: write_dense_output(titan, options)

    # Communicate new vectors to assemblies
    for i_assem, _assembly in enumerate(titan.assembly):  
        update_dynamic_attributes(_assembly,new_state_vectors[i_assem],options)
        _assembly.state_vector = new_state_vectors[i_assem]
        for i_angle, angle in enumerate(angle_names): 
            _assembly.unmodded_angles[i_angle]+=time_step*_assembly.state_vector[10+i_angle]
    

    
    titan.time += time_step
    titan.time = round(titan.time,5)
    

def state_equation(titan,options,time,state_vectors):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
    :param titan: TITAN simulation object.
    :type titan: object
    :param options: Options or configuration object.
    :type options: Options
    :param time: Numeric value for time.
    :type time: float
    :param state_vectors: Value for state vectors.
    :type state_vectors: Any
    :return: Return value.
    :rtype: Any
"""
    if not hasattr(titan,'nfeval'): titan.nfeval = 1
    else: titan.nfeval +=1
    # This state equation will for each assembly compute the rate of change of a state vector (at that state),
    # State vectors can be passed flattened, need to account for this
    #state_vectors = np.array(state_vectors)
    reshape_flat = False
    if not isinstance(state_vectors[0], (list,np.ndarray)):
        reshape_flat = True
        state_vectors = unflatten_state_vectors(titan, options, state_vectors)
            #state_vectors = np.reshape(state_vectors,[-1,13])

    # First we communicate the state vector to assembly attributes
    # if titan.iter>0:
    unaltered_states = []
    for _assembly, state_vector in zip(titan.assembly,state_vectors):
        unaltered_states.append(_assembly.state_vector)
        update_dynamic_attributes(_assembly,state_vector,options)
    
    # Then business as usual for computing forces...
    aerothermo.compute_aerothermo(titan, options)

    aero_states = [copy(_assembly.aerothermo) for _assembly in titan.assembly]
    forces.compute_aerodynamic_forces(titan, options)
    forces.compute_aerodynamic_moments(titan, options)
    if options.dynamics.augmented_state:
        thermal.compute_thermal(titan,options)

    # Then determine the necessary derivatives to return the state vector(s)
    d_dt_state_vectors = []
    for _assembly in titan.assembly:
        angularDerivatives = dynamics.compute_angular_derivatives(_assembly, options)
        cartesianDerivatives = dynamics.compute_cartesian_derivatives(_assembly, options)

        if options.vehicle: # Aim to keep the aoa=0 condition
            gamma_dot = cartesianDerivatives.dx*cartesianDerivatives.dw - cartesianDerivatives.dz*cartesianDerivatives.du
            gamma_dot /= cartesianDerivatives.dx**2 + cartesianDerivatives.dz**2
            #_assembly.pitch = _assembly.trajectory.gamma
            angularDerivatives.dpitch = gamma_dot
            angularDerivatives.dyaw = 0
            angularDerivatives.droll = 0

            angularDerivatives.ddyaw  = 0
            angularDerivatives.ddroll = 0


        # Use quaternion derivative equation 
        omega_body = np.array([angularDerivatives.droll,angularDerivatives.dpitch,angularDerivatives.dyaw], dtype=float)
        # Subtract Planetary rotation
        omega_body -= Rot.from_quat(_assembly.state_vector[6:10]).inv().apply(
            [0, 0, options.planet.omega()]
            )

        omega_q = np.hstack([omega_body, 0.])
        d_q  = 0.5 *  quaternion_mult(_assembly.quaternion,omega_q)

        d_dt_state_vector = [cartesianDerivatives.dx,
                                   cartesianDerivatives.dy,
                                   cartesianDerivatives.dz,
                                   cartesianDerivatives.du,
                                   cartesianDerivatives.dv,
                                   cartesianDerivatives.dw,
                                   d_q[0],
                                   d_q[1],
                                   d_q[2],
                                   d_q[3],
                                   angularDerivatives.ddroll,
                                   angularDerivatives.ddpitch,
                                   angularDerivatives.ddyaw,]
        if options.dynamics.augmented_state: 
            for component in _assembly.components:
                d_dt_state_vector.append(component.Tdot)
                d_dt_state_vector.append(component.mdot)
        d_dt_state_vectors.append(d_dt_state_vector)
    
    # Finally reset the Dynamic state to be controlled by the chosen propagator
    for _assembly, return_state in zip(titan.assembly, unaltered_states):
        update_dynamic_attributes(_assembly,return_state,options,force=True)

    if reshape_flat: 
        d_dt_state_vectors = flatten_state_vectors(d_dt_state_vectors)
    return d_dt_state_vectors, aero_states

def update_dynamic_attributes(assembly,state_vector,options, force=False, return_output_array=False):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param assembly: Assembly object to process.
:type assembly: object
:param state_vector: Value for state vector.
:type state_vector: Any
:param options: Options or configuration object.
:type options: Options
:param force: Numeric value for force.
:type force: float
:param return_output_array: Value for return output array.
:type return_output_array: Any
:return: Return value.
:rtype: Any"""
    # This function takes an ECEF/BODY state vector and applies it to all the necessary attributes of a TITAN assembly
    # This ensures the new dynamics code plays nicely with other parts of TITAN.

    if not np.array_equal(assembly.state_vector,state_vector) or force: # Only need to update if state vector is different
        # Update ECEF state...
        assembly.position[0] = state_vector[0]
        assembly.position[1] = state_vector[1]
        assembly.position[2] = state_vector[2]

        assembly.velocity[0] = state_vector[3]
        assembly.velocity[1] = state_vector[4]
        assembly.velocity[2] = state_vector[5]

        # Update BODY state...
        assembly.quaternion[0] = state_vector[6]
        assembly.quaternion[1] = state_vector[7]
        assembly.quaternion[2] = state_vector[8]
        assembly.quaternion[3] = state_vector[9]
        assembly.quaternion = quaternion_normalize(assembly.quaternion)
        assembly.roll_vel = state_vector[10]
        assembly.pitch_vel = state_vector[11]
        assembly.yaw_vel = state_vector[12]

        if options.dynamics.augmented_state:
            recompute_mass = False
            for i_component, component in enumerate(assembly.objects):
                component.temperature = state_vector[13+2*i_component]
                assembly.aerothermo.temperature[component.facet_index] = component.temperature
                if not component.mass == state_vector[14+2*i_component]:
                    recompute_mass = True
                    if component.mass >0:
                        component.material.density *= state_vector[14+2*i_component]/component.mass
                    component.mass = state_vector[14+2*i_component]
                    if component.material.density < 0:
                        component.material.density = 0
                        component.mass = 0
                    assembly.mesh.vol_density[assembly.mesh.vol_tag == component.id] = component.material.density
                    assembly.aerothermo.temperature[component.facet_index] = component.temperature
            if recompute_mass: assembly.compute_mass_properties()

        # Communicate state to other assembly attributes...
        [latitude, longitude, altitude] = pymap3d.ecef2geodetic(assembly.position[0], assembly.position[1], assembly.position[2],
                                        ell=pymap3d.Ellipsoid(semimajor_axis = options.planet.ellipsoid()['a'], semiminor_axis = options.planet.ellipsoid()['b']),
                                        deg = False);

        assembly.trajectory.latitude = latitude
        assembly.trajectory.longitude = longitude
        assembly.trajectory.altitude = altitude

        R_ECEF_from_NED = frames.R_ECEF_from_NED(lat = assembly.trajectory.latitude, lon = assembly.trajectory.longitude)
        R_NED_from_B_quat = (R_ECEF_from_NED).inv()*Rot.from_quat(assembly.quaternion)
        [yaw,pitch,roll] = R_NED_from_B_quat.as_euler('ZYX')

        assembly.roll = roll
        assembly.yaw = yaw
        assembly.pitch = pitch

        [vEast, vNorth, vUp] = pymap3d.uvw2enu(assembly.velocity[0], assembly.velocity[1], assembly.velocity[2], latitude, longitude, deg=False)

        assembly.trajectory.gamma = np.arcsin(np.dot(assembly.position, assembly.velocity)/(np.linalg.norm(assembly.position)*np.linalg.norm(assembly.velocity)))
        assembly.trajectory.chi = np.arctan2(vEast,vNorth)

        #ECEF_2_B
        [Vx_B, Vy_B, Vz_B] =  Rot.from_quat(assembly.quaternion).inv().apply(assembly.velocity)
        assembly.trajectory.velocity = np.linalg.norm([Vx_B, Vy_B, Vz_B])

        assembly.aoa = np.arctan2(Vz_B,Vx_B)
        #if options.vehicle: assembly.aoa = 0
        assembly.slip = np.arcsin(Vy_B/np.sqrt(Vx_B**2 + Vy_B**2 +  Vz_B**2))
    if return_output_array:
        try: 
            angular_momentum = assembly.inertia @ np.array([assembly.roll_vel,assembly.pitch_vel,assembly.yaw_vel] )
            momentum_norm = np.linalg.norm(angular_momentum)
            output_array  = np.array([assembly.id,assembly.mass,assembly.trajectory.altitude,
                                        assembly.trajectory.velocity,assembly.trajectory.gamma*180/np.pi,assembly.trajectory.chi*180/np.pi,
                                        assembly.trajectory.latitude*180/np.pi,assembly.trajectory.longitude*180/np.pi,
                                        assembly.aoa*180/np.pi,assembly.slip*180/np.pi,
                                        assembly.position[0],assembly.position[1],assembly.position[2],
                                        assembly.velocity[0],assembly.velocity[1],assembly.velocity[2],
                                        assembly.COG[0],assembly.COG[1],assembly.COG[2],
                                        assembly.roll*180/np.pi,assembly.pitch*180/np.pi,assembly.yaw*180/np.pi,
                                        assembly.unmodded_angles[0]*180/np.pi,assembly.unmodded_angles[1]*180/np.pi,assembly.unmodded_angles[2]*180/np.pi, 
                                        assembly.roll_vel*180/np.pi,assembly.pitch_vel*180/np.pi,assembly.yaw_vel*180/np.pi,
                                        np.linalg.norm([assembly.roll_vel,assembly.pitch_vel,assembly.yaw_vel])*180/np.pi,
                                        angular_momentum[0], angular_momentum[1], angular_momentum[2], momentum_norm,
                                        assembly.quaternion[3],assembly.quaternion[0],assembly.quaternion[1],assembly.quaternion[2]])
        except: 
            angular_momentum = np.zeros(3)
            momentum_norm = 0
            output_array  = np.array([assembly.id,assembly.mass,assembly.trajectory.altitude,
                        assembly.trajectory.velocity,assembly.trajectory.gamma*180/np.pi,assembly.trajectory.chi*180/np.pi,
                        assembly.trajectory.latitude*180/np.pi,assembly.trajectory.longitude*180/np.pi,
                        assembly.aoa*180/np.pi,assembly.slip*180/np.pi,
                        assembly.position[0],assembly.position[1],assembly.position[2],
                        assembly.velocity[0],assembly.velocity[1],assembly.velocity[2],
                        assembly.COG[0],assembly.COG[1],assembly.COG[2],
                        assembly.roll*180/np.pi,assembly.pitch*180/np.pi,assembly.yaw*180/np.pi,
                        assembly.unmodded_angles[0]*180/np.pi,assembly.unmodded_angles[1]*180/np.pi,assembly.unmodded_angles[2]*180/np.pi, 
                        assembly.roll_vel*180/np.pi,assembly.pitch_vel*180/np.pi,assembly.yaw_vel*180/np.pi,
                        np.linalg.norm([assembly.roll_vel,assembly.pitch_vel,assembly.yaw_vel])*180/np.pi,
                        angular_momentum[0], angular_momentum[1], angular_momentum[2], momentum_norm,
                        assembly.quaternion[3],assembly.quaternion[0],assembly.quaternion[1],assembly.quaternion[2]])
        return output_array
    return assembly

def construct_state_vector(assembly, augmented = False):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param assembly: Assembly object to process.
:type assembly: object
:param augmented: Value for augmented.
:type augmented: Any"""
    assembly.state_vector = [0 for _ in range(13)]

    assembly.state_vector[0]  = assembly.position[0]
    assembly.state_vector[1]  = assembly.position[1]
    assembly.state_vector[2]  = assembly.position[2]

    assembly.state_vector[3]  = assembly.velocity[0]
    assembly.state_vector[4]  = assembly.velocity[1]
    assembly.state_vector[5]  = assembly.velocity[2]

    assembly.state_vector[6]  = assembly.quaternion[0]
    assembly.state_vector[7]  = assembly.quaternion[1]
    assembly.state_vector[8]  = assembly.quaternion[2]
    assembly.state_vector[9]  = assembly.quaternion[3]

    assembly.state_vector[10]  = assembly.roll_vel
    assembly.state_vector[11]  = assembly.pitch_vel
    assembly.state_vector[12]  = assembly.yaw_vel    

    if augmented: 
        for component in assembly.components:
            assembly.state_vector.append(component.temperature)
            assembly.state_vector.append(component.mass)

    assembly.state_vector_prior = []
    assembly.derivs_prior = []

def collect_state_vectors(titan,options):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param titan: TITAN simulation object.
:type titan: object
:param options: Options or configuration object.
:type options: Options
:return: Return value.
:rtype: Any"""
    # Collect state vectors

    current_state_vectors = []

    n_prior = titan.post_event_iter if titan.post_event_iter<options.dynamics.n_states_to_hold else options.dynamics.n_states_to_hold
    n_derivs = titan.post_event_iter if titan.post_event_iter<options.dynamics.n_derivs_to_hold else options.dynamics.n_derivs_to_hold
    state_vectors_prior = [[] for i_states in range(n_prior)] # It's easier to do this with lists as the shape of our priors can change
    derivatives_prior = [[] for i_derivs in range(n_derivs)] # Even if it is very ugly

    for _assembly in titan.assembly:

        if not hasattr(_assembly,'state_vector'): construct_state_vector(_assembly, options.dynamics.augmented_state) 
        #^ Something of a hack but assemblies must be fully instantiated *before* the state vectors can be constructed
        current_state_vectors.append(_assembly.state_vector)

        # Collect prior states
        for i_states in range(n_prior):
            state_vectors_prior[i_states].append(_assembly.state_vector_prior[i_states])

        for i_states in range(n_derivs): 
            derivatives_prior[i_states].append(_assembly.derivs_prior[i_states])

    # Append states to prior
    for _assembly in titan.assembly: 
        if n_prior==options.dynamics.n_states_to_hold and len(_assembly.state_vector_prior)>0:
            _assembly.state_vector_prior.pop(0)
        _assembly.state_vector_prior.append(_assembly.state_vector)

    return current_state_vectors, state_vectors_prior, derivatives_prior

def append_derivatives(titan,options,new_derivs):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param titan: TITAN simulation object.
:type titan: object
:param options: Options or configuration object.
:type options: Options
:param new_derivs: Value for new derivs.
:type new_derivs: Any"""
    n_derivs = titan.post_event_iter if titan.post_event_iter<options.dynamics.n_derivs_to_hold else options.dynamics.n_derivs_to_hold
    for i_assem, _assembly, in enumerate(titan.assembly):
        if n_derivs==options.dynamics.n_derivs_to_hold and len(_assembly.derivs_prior)>0:
            _assembly.derivs_prior.pop(0)
        _assembly.derivs_prior.append(new_derivs[i_assem])

def write_dense_output(titan, options):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param titan: TITAN simulation object.
:type titan: object
:param options: Options or configuration object.
:type options: Options"""
    ## This function writes outputs of the previous iteration as a dense output as specified by the time fidelity option
    true_time = titan.time
    times = np.arange(titan.last_output_time+options.time_fidelity,true_time+titan.rk_adapt.step_size, options.time_fidelity)
    ## Some sanity checks
    times = times[np.where(times>true_time)]
    times = times[np.where(times<true_time+titan.rk_adapt.step_size)]
    if options.write_dense_solutions: surface_solutions = [output.create_surface_solution(_assembly,options) for _assembly in titan.assembly]
    if len(times)>0:
        prior_states = copy(unflatten_state_vectors(titan,options,titan.rk_adapt.y))
        interpolant = titan.rk_adapt.dense_output()
        times += interpolant.t_min - true_time
        n_assem = len(titan.assembly)
        data_array = np.zeros([len(times)*n_assem,38])
        
        # Some more sanity checks
        if not np.min(times)>=interpolant.t_min:
            warn('Extrapolating interpolant backwards! Past valid t={} to t={}'.format(interpolant.t_min,np.min(times)))
        if not np.max(times)<=interpolant.t_max:
            warn('Extrapolating interpolant forwards! Past valid t={} to t={}'.format(interpolant.t_max,np.max(times)))

        timestep_func = partial(generate_dense_timestep,titan,options,interpolant)

        for i_time, time in enumerate(times):
            timestep_data, overwrite = timestep_func(time)
            data_array[i_time*n_assem:i_time*n_assem+n_assem,:] = timestep_data
            if len(overwrite)>0 and options.write_dense_solutions: 
                [output.update_surface_solution(_assembly,options,surface_solution,_overwrite) for _assembly, surface_solution, _overwrite in zip(titan.assembly, surface_solutions, overwrite)] 
            if options.write_dense_solutions:
                for _assembly, solution in zip(titan.assembly,surface_solutions):
                    output.write_surface_solution(options, solution, _assembly.id, 
                                                  np.round(time-interpolant.t_min + true_time,6),
                                                  folder='Dense_surface_solution')
            
        for _assembly, state in zip(titan.assembly,prior_states): update_dynamic_attributes(_assembly, state, options)

        header = [['Time', 'Assembly_ID','Mass','Altitude','Velocity',
                'FlightPathAngle','HeadingAngle','Latitude','Longitude',
                'AngleAttack','AngleSideslip','ECEF_X','ECEF_Y','ECEF_Z',
                'ECEF_vU','ECEF_vV','ECEF_vW','BODY_COM_X','BODY_COM_Y',
                'BODY_COM_Z','Roll','Pitch','Yaw','distRoll','distPitch',
                'distYaw','velRoll','velPitch','velYaw','magnitudeOmega',
                'angularMomentum_x','angularMomentum_y','angularMomentum_z',
                'magnitudeAngularMomentum','Quat_w','Quat_x','Quat_y','Quat_z']]
        data_array[:,0] += true_time - interpolant.t_min
        data_array[:,0] = np.round(data_array[:,0],6)
        df = pd.DataFrame(data_array,columns=header)
        header = True if not os.path.exists(options.output_folder + '/Data/'+ 'data_smooth.csv') else False
        titan.last_output_time=np.max(times)-interpolant.t_min + true_time
        df.to_csv(options.output_folder + '/Data/'+ 'data_smooth.csv',header=header,mode='a',index=False)

def generate_dense_timestep(titan, options, interpolant, time):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param titan: TITAN simulation object.
:type titan: object
:param options: Options or configuration object.
:type options: Options
:param interpolant: Value for interpolant.
:type interpolant: Any
:param time: Numeric value for time.
:type time: float
:return: Return value.
:rtype: Any"""
    
    n_assem = len(titan.assembly)
    state_vectors = unflatten_state_vectors(titan, options, interpolant(time))
    data_array = np.zeros([n_assem,38])
    data_array[:,0] = np.array([time for _ in range(n_assem)])
    overwrite_solutions = []
    for i_assem, _assembly in enumerate(titan.assembly): 
        data_array[i_assem,1:] = update_dynamic_attributes(_assembly, state_vectors[i_assem], options, return_output_array=True)
        if hasattr(_assembly,'prev_surf_data'):
            overwrite_data = copy(_assembly.prev_surf_data)
            lerp_value = (time-interpolant.t_min)/(interpolant.t_max - interpolant.t_min)
            for field in overwrite_data.keys():
                try:
                    overwrite_data[field][:] = (1-lerp_value)*np.array(_assembly.prev_surf_data[field][:]) + lerp_value * getattr(_assembly.aerothermo,field)
                except: #TODO Fix this ugly hack
                    try:
                        param, species = field.split('_')
                        overwrite_data[field][:] = (1-lerp_value)*np.array(_assembly.prev_surf_data[field][:])
                        overwrite_data[field][:] += lerp_value * getattr(_assembly.byproducts,param)[species]
                    except: pass
            overwrite_solutions.append(overwrite_data)
    return data_array, overwrite_solutions
    

def get_integrator_func(options, choice):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param options: Options or configuration object.
:type options: Options
:param choice: Value for choice.
:type choice: Any
:return: Return value.
:rtype: Any"""

    print('Selected...')
    if 'area' in choice:
        options.dynamics.n_derivs_to_hold = 1
        print('...projected area heuristic')
        warn('This integrator is still in development! Expect issues')
        return partial(proj_area_adapt_wrapper,23)
    if 'legacy' in choice:
        print('...legacy propagation, note these methods are deprecated.')
        return None
    if 'euler' in choice: 
        print('...Euler propagation')
        return explicit_euler
    if 'bwd' in choice and not 'legacy' in choice: 
        options.dynamics.n_states_to_hold = 1
        print('...backward difference propagation')
        return explicit_bwd_diff
    if 'adapt' in choice:
        n_rk = int(choice.partition('rk')[-1][0])
        n_ab = int(choice.partition('ab')[-1][0])
        if n_ab>5:
            print('NB: Only Adams-Bashforth methods of order 2-5 are implemented! Setting order to 5 to use...')
            n_ab = 5
        if n_rk>5:
            print('NB: Only Runge-Kutta methods of order 2-5 are implemented! Setting order to 5 to use...')
            n_rk = 5
        options.dynamics.n_derivs_to_hold = n_ab - 1
        print('...adaptive decoupling with AB{} and RK{}'.format(n_ab,n_rk))
        return partial(adaptive_integrator_selector,n_ab,n_rk)
    if 'rk' in choice or 'dop' in choice: 
        if len(choice.replace('rk',''))>1:
            if '45' in choice: 
                algo = integrate.RK45
                print('...scipy RK45 propagation')
            elif 'dop853' in choice: 
                algo = integrate.DOP853
                print('...scipy DOP853 propagation')
            elif '23' in choice: 
                algo = integrate.RK23
                print('...scipy RK23 propagation')
            return partial(explicit_rk_adapt_wrapper,algo)
        else:
            N = int(choice.replace('rk',''))
            print ('... RK{} propagation'.format(N))
            return partial(explicit_rk_N,N)
    if 'ab' in choice: 
        n = int(choice[2:])
        if n>5:
            print('NB: Only Adams-Bashforth methods of order 2-5 are implemented! Setting order to 5 to use...')
            n = 5
        options.dynamics.n_derivs_to_hold = n - 1
        print('...Adams-Bashforth {}th order propagation'.format(n))
        if n == 5 :
            warn_msg = 'The AB5 Method is unstable for fast chaotic tumbling \nIf your simulation involves fast spinning objects with high area-to-mass ratio consider another method'
            warn(warn_msg)
        return partial(explicit_adams_bashforth_n,n)
    raise Exception('Invalid propagator')

#############################################################################################################################################
#############################################################################################################################################
################################################## INTEGRATOR PARAMETERS  ###################################################################
#############################################################################################################################################
#############################################################################################################################################

## Butcher tableaus, can be added to just make sure you correctly set N (e.g. Heun's method etc.)
RK_tableaus =  {'1': [[0.0]],
                '2': [[0.0],
                      [2/3,  2/3]],
                '3': [[0.0],
                      [0.5,  0.5],
                      [1.0, -1.0,   -2.0]],
	            '23':[[0.5,  0.5],
                      [0.75, 0,      0.75],
                      [1.0,  2/9,    1/3,   4/9]],
                '4': [[0.0],
                      [0.5,  0.5],
                      [0.5,  0.0,    0.5],
                      [1.0,  0.0,    0.0,   1.0]],
                '5': [[0.0],
                      [1/3,  1/3],
                      [2/5,  4/25,   6/25],
                      [1.0,  1/4,   -3.0,   15/4],
                      [2/3,  2/27,  10/9,  -50/81,  8/81],
                      [4/5,  2/25,  12/25,   2/15,  8/75]]
                }
## Bottom row of Butcher tableaus
RK_k_factors = {'2' :[1/4,    3/4],
                '23':[7/24,   1/4,     1/3,     1/8],
                '3' :[1/6,    2/3,    1/6],
                '4' :[1/6,    1/3,     1/3,     1/6],
                '5' :[23/192,   0, 125/192,        0,  -27/64, 125/192]
                }
## Number of fevals for each RK model (written like this for extensibility)
RK_N_actual = {'2':2, '23':3, '3':3, '4':4, '5':6}
## Adaptive error coefficients for RK models
RK_Error = {'23':[2/9, 1/3, 4/9,0],
            '45':[]}
## Adaptive error orders for RK models
RK_order = {'23':2}
## Adaptive tolerances
Atol = 1e-3
Rtol = 0.1
## Adams - Bashforth Coefficients
AB_coeffs = {'1' : [       1.0],
             '2' : [  -0.5,1.5], 
             '3' : [   5.0/12.0,    -16.0/12.0,    23.0/12.0], 
             '4' : [  -9.0/24.0,     37.0/24.0,   -59.0/24.0,     55.0/24.0],
             '5' : [251.0/720.0, -1274.0/720.0, 2616.0/720.0, -2774.0/720.0, 1901.0/720.0]}

#############################################################################################################################################
#############################################################################################################################################
###########################################################  ALGORITHMS  ####################################################################
#############################################################################################################################################
#############################################################################################################################################
def explicit_euler(state_vectors,state_vectors_prior,derivatives_prior,dt,titan,options):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param state_vectors: Value for state vectors.
:type state_vectors: Any
:param state_vectors_prior: Value for state vectors prior.
:type state_vectors_prior: Any
:param derivatives_prior: Value for derivatives prior.
:type derivatives_prior: Any
:param dt: Numeric value for dt.
:type dt: float
:param titan: TITAN simulation object.
:type titan: object
:param options: Options or configuration object.
:type options: Options
:return: Return value.
:rtype: Any"""
    new_state_vectors = []
    d_dt_state_vectors, aero_states = state_equation(titan,options,dt,state_vectors)
    for i_assem, _assembly in enumerate(titan.assembly):
        new_vector = []
        new_vector = np.array(state_vectors[i_assem])+dt*np.array(d_dt_state_vectors[i_assem])
        new_state_vectors.append(new_vector)
        _assembly.aerothermo = copy(aero_states[i_assem])
    return new_state_vectors, d_dt_state_vectors

def explicit_bwd_diff(state_vectors,state_vectors_prior,derivatives_prior,dt,titan,options):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param state_vectors: Value for state vectors.
:type state_vectors: Any
:param state_vectors_prior: Value for state vectors prior.
:type state_vectors_prior: Any
:param derivatives_prior: Value for derivatives prior.
:type derivatives_prior: Any
:param dt: Numeric value for dt.
:type dt: float
:param titan: TITAN simulation object.
:type titan: object
:param options: Options or configuration object.
:type options: Options
:return: Return value.
:rtype: Any"""
    new_state_vectors = []
    if titan.post_event_iter==0:
        new_state_vectors, d_dt_state_vectors = explicit_euler(state_vectors,state_vectors_prior,
                                                                         derivatives_prior,dt,titan,options)
    else:
        d_dt_state_vectors, aero_states = state_equation(titan,options,dt,state_vectors)
        for i_assem, _assembly in enumerate(titan.assembly):
            new_vector = np.array(state_vectors_prior[0][i_assem])+2*dt*np.array(d_dt_state_vectors[i_assem])
            new_state_vectors.append(new_vector)
            _assembly.aerothermo = copy(aero_states[i_assem])
    return new_state_vectors, d_dt_state_vectors

def explicit_adams_bashforth_n(N,state_vectors,state_vectors_prior,derivatives_prior,dt,titan,options):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param N: Integer value for n.
:type N: int
:param state_vectors: Value for state vectors.
:type state_vectors: Any
:param state_vectors_prior: Value for state vectors prior.
:type state_vectors_prior: Any
:param derivatives_prior: Value for derivatives prior.
:type derivatives_prior: Any
:param dt: Numeric value for dt.
:type dt: float
:param titan: TITAN simulation object.
:type titan: object
:param options: Options or configuration object.
:type options: Options
:return: Return value.
:rtype: Any"""
    new_state_vectors = []

    d_dt_state_vectors, aero_states = state_equation(titan,options,dt,state_vectors)
    derivatives_prior.append(d_dt_state_vectors)
    N_derivs = len(derivatives_prior) if len(derivatives_prior) < N else N

    for i_assem, _assembly in enumerate(titan.assembly):
        new_vector = np.array(state_vectors[i_assem])
        for i_prior in range(N_derivs):
            new_vector += dt*AB_coeffs[str(N_derivs)][i_prior] * np.array(derivatives_prior[i_prior][i_assem])
        new_state_vectors.append(new_vector)
        _assembly.aerothermo = copy(aero_states[i_assem])
    return new_state_vectors, d_dt_state_vectors

def explicit_rk_adapt_wrapper(algorithm, state_vectors,state_vectors_prior,derivatives_prior,dt,titan,options):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param algorithm: Value for algorithm.
:type algorithm: Any
:param state_vectors: Value for state vectors.
:type state_vectors: Any
:param state_vectors_prior: Value for state vectors prior.
:type state_vectors_prior: Any
:param derivatives_prior: Value for derivatives prior.
:type derivatives_prior: Any
:param dt: Numeric value for dt.
:type dt: float
:param titan: TITAN simulation object.
:type titan: object
:param options: Options or configuration object.
:type options: Options
:return: Return value.
:rtype: Any"""
    if not hasattr(titan,'rk_params'): recompute_params = True
    elif not np.shape(titan.rk_params['state'])==np.shape(np.array(flatten_state_vectors(state_vectors))): 
        recompute_params = True
    else: recompute_params = False
    if recompute_params: 
        if titan.post_event_iter>0: titan.time-=dt
        titan.rk_params = {'time'    : titan.time, 
                           'state'   : np.array(flatten_state_vectors(state_vectors)),
                           't_end'   : options.dynamics.t_end, 
                           't_first' : options.dynamics.dt_initial,  # Prefer a small initial timestep to combat discontinuities
                           't_max'   : options.dynamics.dt_max,
                           'dense'   : options.time_fidelity>0}

    if not hasattr(titan, 'rk_fun')   or recompute_params: 
        def rk_wrapper(titan,options,time,vector): 
            """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param titan: TITAN simulation object.
:type titan: object
:param options: Options or configuration object.
:type options: Options
:param time: Numeric value for time.
:type time: float
:param vector: Value for vector.
:type vector: list[float]
:return: Return value.
:rtype: Any"""
            return state_equation(titan,options,time,vector)[0]
        titan.rk_fun=partial(rk_wrapper,titan,options)

    if not hasattr(titan, 'rk_adapt') or recompute_params: titan.rk_adapt=algorithm(fun=titan.rk_fun,
                                                                                    t0=titan.rk_params['t_first'],
                                                                                    y0=titan.rk_params['state'],
                                                                                    t_bound=titan.rk_params['t_end'],
                                                                                    first_step=titan.rk_params['t_first'],
                                                                                    max_step=titan.rk_params['t_max'])
    if titan.time>options.dynamics.t_end:
        print('Propagation concluding ({} function evaluations)'.format(titan.rk_adapt.nfev))
        titan.end_trigger = True
    elif titan.rk_adapt.status == 'running':
        titan.rk_adapt.max_step = dt
        titan.rk_adapt.step()
    else: 
        print('Propagator concluded with status {} ({} function evaluations)'.format(titan.rk_adapt.status,titan.rk_adapt.nfev))
        titan.end_trigger = True

    titan.delta_t = titan.rk_adapt.step_size
    if options.verbose: print('Propagated dt={}'.format(titan.delta_t))
    return unflatten_state_vectors(titan, options, titan.rk_adapt.y), None

def proj_area_adapt_wrapper(N, state_vectors,state_vectors_prior,derivatives_prior,dt,titan,options):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
    :param N: Integer value for n.
    :type N: int
    :param state_vectors: Value for state vectors.
    :type state_vectors: Any
    :param state_vectors_prior: Value for state vectors prior.
    :type state_vectors_prior: Any
    :param derivatives_prior: Value for derivatives prior.
    :type derivatives_prior: Any
    :param dt: Numeric value for dt.
    :type dt: float
    :param titan: TITAN simulation object.
    :type titan: object
    :param options: Options or configuration object.
    :type options: Options
    :return: Return value.
    :rtype: Any
"""
    if titan.post_event_iter==0:
        new_state_vectors, d_dt_state_vectors = explicit_euler(state_vectors,state_vectors_prior,
                                                                         derivatives_prior,dt,titan,options)
        titan.rk_params = 'Pip'
        return new_state_vectors, d_dt_state_vectors
    state_vectors = np.array(state_vectors)
    ## Should first recover the current timestep projected area from aerothermo class
    area_divergence = []
    for _assembly in titan.assembly:
        if not hasattr(_assembly.aerothermo,'proj_area'): _assembly.aerothermo.proj_area = 1
        area_divergence.append(1/_assembly.aerothermo.proj_area)
    ## Then we want to do get our derivatives based upon some RK model
    dt = 0.001*titan.delta_t if titan.iter==0 else titan.delta_t
    k_n = [np.array(derivatives_prior[-1])] ## Via FSAL
    for i_k in range(RK_N_actual[str(N)]):
        k_state_vectors = np.array(state_vectors)
        for i_coeff in range(i_k): k_state_vectors += RK_tableaus[str(N)][i_k][i_coeff] * dt * k_n[i_coeff]
        if i_k==0:
            d_dt_state_vectors, aero_states = state_equation(titan, options, dt + RK_tableaus[str(N)][i_k][0] * dt,k_state_vectors)
        else: d_dt_state_vectors, final_states = state_equation(titan, options, dt + RK_tableaus[str(N)][i_k][0] * dt,k_state_vectors)
        k_n.append(np.array(d_dt_state_vectors))

    derivs_high_order = np.zeros_like(derivatives_prior[-1])
    derivs_low_order  = np.zeros_like(derivatives_prior[-1])
    for i_factor, factor in enumerate(RK_k_factors[str(N)]):
        derivs_high_order += factor*k_n[i_factor]
        derivs_low_order  += RK_Error[str(N)][i_factor]*k_n[i_factor]
    new_state_vectors = state_vectors+dt*derivs_high_order
    new_derivatives = derivs_high_order

    ## Afterwards we can compare the errors of 3dof and 6dof propagation
    error_6DoF = np.max(abs(derivs_high_order-derivs_low_order),axis=0)
    error_3DoF = np.max(abs(derivs_high_order[:,:6]-derivs_low_order[:,:6]),axis=0)

    magnitude_previous = np.max(abs(state_vectors),axis=0)
    magnitude_current = np.max(abs(new_state_vectors),axis=0)
    
    tol_6dof = Atol+Rtol*dt*np.max([magnitude_current,magnitude_previous],axis=0)
    tol_3dof = Atol+Rtol*dt*np.max([magnitude_previous[:6],magnitude_current[:6]],axis=0)

    scaled_E_6dof = np.linalg.norm(error_6DoF/tol_6dof)
    scaled_E_3dof = np.linalg.norm(error_3DoF/tol_3dof)
    print('Errors of {} 6Dof, {} 3Dof'.format(scaled_E_6dof,scaled_E_3dof))
    ## Finally we can recover our candidate step sizes
    factor_3dof = 0.9*(1/scaled_E_6dof)**(1/(RK_order[str(N)]+1))
    factor_6dof = 0.9*(1/scaled_E_3dof)**(1/(RK_order[str(N)]+1))
    # h_6dof = dt*0.9*(1/scaled_E_6dof)**(1/(RK_order[str(N)]+1))
    # h_3dof = dt*0.9*(1/scaled_E_3dof)**(1/(RK_order[str(N)]+1))
    print('Factors are 6Dof = {}, 3Dof = {}'.format(factor_6dof,factor_3dof))
    ## Now to decide which one to use, compare the rate of change of projected areas...
    high_factor = max(factor_6dof,factor_3dof)
    low_factor = min(factor_6dof,factor_3dof)
    for i_area, aero in enumerate(final_states):
        area_divergence[i_area]=abs(area_divergence[i_area]*aero.proj_area-1)
    ## "Area divergence" represents the level of change in projected area the flow "sees", 0 is no change, higher values are bigger changes
    print('AD of {}'.format(area_divergence))
    AD = max(area_divergence)
    threshold = 0.0
    k=5.0
    ## For a high area divergence we need to accurately resolve the attitude motion
    bridged_h = high_factor*np.exp(k*(threshold-AD))
    print('Bridged dt of {}'.format(bridged_h))
    factor = min(high_factor,max(bridged_h,low_factor,0.2),10)
    titan.delta_t = min(titan.delta_t*factor,options.dynamics.time_step)
    print('Factor {} gives a dt of {}'.format(factor,titan.delta_t))
    new_state_vectors = state_vectors+titan.delta_t*derivs_high_order
    #if AD<threshold: new_state_vectors[:,:6] = state_vectors[:,:6]+titan.delta_t*k_n[0][:,:6]
    for i_assem, _assembly in enumerate(titan.assembly): _assembly.aerothermo = aero_states[i_assem]
    return new_state_vectors, new_derivatives


def explicit_rk_N(N,state_vectors,state_vectors_prior,derivatives_prior,dt,titan,options):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
    :param N: Integer value for n.
    :type N: int
    :param state_vectors: Value for state vectors.
    :type state_vectors: Any
    :param state_vectors_prior: Value for state vectors prior.
    :type state_vectors_prior: Any
    :param derivatives_prior: Value for derivatives prior.
    :type derivatives_prior: Any
    :param dt: Numeric value for dt.
    :type dt: float
    :param titan: TITAN simulation object.
    :type titan: object
    :param options: Options or configuration object.
    :type options: Options
    :return: Return value.
    :rtype: Any
"""
    k_n = []
    for i_k in range(RK_N_actual[str(N)]):
        k_state_vectors = state_vectors
        for i_coeff in range(i_k): 
            delta_tableau = states_op(titan, options, k_n[i_coeff], RK_tableaus[str(N)][i_k][i_coeff] * dt,'*')
            k_state_vectors = states_op(titan, options, k_state_vectors, delta_tableau,'sv+')
        if i_k==0:
            d_dt_state_vectors, aero_states = state_equation(titan, options, dt + RK_tableaus[str(N)][i_k][0] * dt,k_state_vectors)
        else: d_dt_state_vectors, _ = state_equation(titan, options, dt + RK_tableaus[str(N)][i_k][0] * dt,k_state_vectors)
        k_n.append(d_dt_state_vectors)
    new_state_vectors = state_vectors

    for i_k in range(RK_N_actual[str(N)]): 
        delta_factors = states_op(titan, options, k_n[i_k], RK_k_factors[str(N)][i_k] * dt, '*')
        new_state_vectors = states_op(titan, options, new_state_vectors, delta_factors, 'sv+')
    for i_assem, _assembly in enumerate(titan.assembly): _assembly.aerothermo = aero_states[i_assem]
    return new_state_vectors, k_n[0]

def adaptive_integrator_selector(N_AB, N_RK,state_vectors,state_vectors_prior,derivatives_prior,dt,titan,options):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
    :param N_AB: Integer value for n ab.
    :type N_AB: int
    :param N_RK: Integer value for n rk.
    :type N_RK: int
    :param state_vectors: Value for state vectors.
    :type state_vectors: Any
    :param state_vectors_prior: Value for state vectors prior.
    :type state_vectors_prior: Any
    :param derivatives_prior: Value for derivatives prior.
    :type derivatives_prior: Any
    :param dt: Numeric value for dt.
    :type dt: float
    :param titan: TITAN simulation object.
    :type titan: object
    :param options: Options or configuration object.
    :type options: Options
    :return: Return value.
    :rtype: Any
"""
    ## This algorithm will use Adams Bashforth unless extreme angular accelerations are detected, in that case we use RK
    ## A somewhat experimental method that shouldn't be any less accurate than either of the methods supplied
    if titan.post_event_iter==0: return explicit_adams_bashforth_n(N_AB,state_vectors,state_vectors_prior,
                                                                   derivatives_prior,dt,titan,options)

    spins = []
    for _assembly in titan.assembly:
        angularDerivatives = dynamics.compute_angular_derivatives(_assembly)
        spins.append([angularDerivatives.ddroll,angularDerivatives.ddpitch,angularDerivatives.ddyaw])
    spin_max = np.max(np.abs(spins))

    AB_new_state_vectors, AB_d_dt_state_vectors = explicit_adams_bashforth_n(N_AB,state_vectors,state_vectors_prior,
                                                                             derivatives_prior,dt,titan,options)
    RK_new_state_vectors = np.zeros_like(AB_new_state_vectors)
    RK_d_dt_state_vectors = np.zeros_like(AB_d_dt_state_vectors)

    
    bridging = [(erf(150*(options.dynamics.acceleration_threshold-spin_max))+1)/2]
    bridging.append(1-bridging[0])
    thresholds = np.array([i/(N_RK-1) for i in range(N_RK-1)])

    if spin_max > options.dynamics.tumbling_criterion and options.dynamics.tumbling_criterion > 0:
        print('Performing random tumbling!!')
        angles = uniform_direction(4).rvs()
        accelerations = [0.0,0.0,0.0]
        new_state_vectors = AB_new_state_vectors
        d_dt_state_vectors = AB_d_dt_state_vectors
        new_state_vectors[6:10] = angles
        new_state_vectors[10:13] = accelerations
        d_dt_state_vectors[6:] = np.zeros(7)
        return new_state_vectors, d_dt_state_vectors
    elif bridging[1]>0:
        print('Switched to RK{}'.format(np.where(bridging[1]>=thresholds)[0][-1]+2))
        RK_new_state_vectors, RK_d_dt_state_vectors = explicit_rk_N(np.where(bridging[1]>=thresholds)[0][-1]+2,
                                                                    state_vectors,state_vectors_prior,
                                                                    derivatives_prior,dt,titan,options)
    
    new_state_vectors  = bridging[0]*np.array(AB_new_state_vectors)  + bridging[1] * np.array(RK_new_state_vectors)
    d_dt_state_vectors = bridging[0]*np.array(AB_d_dt_state_vectors) + bridging[1] * np.array(RK_d_dt_state_vectors)
    return new_state_vectors, d_dt_state_vectors
    
def unflatten_state_vectors(titan, options, state_vectors):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
    :param titan: TITAN simulation object.
    :type titan: object
    :param options: Options or configuration object.
    :type options: Options
    :param state_vectors: Value for state vectors.
    :type state_vectors: Any
    :return: Return value.
    :rtype: Any
"""
    new_state_vectors = []
    start_pointer = 0
    for _assembly in titan.assembly:
        end_pointer = start_pointer + 13 + 2*len(_assembly.objects) * options.dynamics.augmented_state
        new_state_vectors.append(state_vectors[start_pointer:end_pointer])
        start_pointer = end_pointer
    return new_state_vectors

def flatten_state_vectors(state_vectors):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
    :param state_vectors: Value for state vectors.
    :type state_vectors: Any
    :return: Return value.
    :rtype: Any
"""
    new_state_vectors = []
    for state_vector in state_vectors: [new_state_vectors.append(elem) for elem in state_vector]
    return new_state_vectors

def states_op(titan, options, state_vectors, operand, operation='sv+'):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
    :param titan: TITAN simulation object.
    :type titan: object
    :param options: Options or configuration object.
    :type options: Options
    :param state_vectors: Value for state vectors.
    :type state_vectors: Any
    :param operand: Value for operand.
    :type operand: Any
    :param operation: Value for operation.
    :type operation: Any
    :return: Return value.
    :rtype: Any
"""
    out_sv = []
    if 'sv' in operation:
        for state_1, state_2 in zip(state_vectors, operand):
            out_sv.append([])
            for element_1, element_2 in zip(state_1,state_2):
                match operation:
                    case 'sv+' : out_sv[-1].append(element_1 +  element_2)
                    case 'sv-' : out_sv[-1].append(element_1 -  element_2)
                    case 'sv*' : out_sv[-1].append(element_1 *  element_2)
                    case 'sv/' : out_sv[-1].append(element_1 /  element_2)
                    case 'sv**': out_sv[-1].appned(element_1 ** element_2)
    else:
        for state in state_vectors:
            out_sv.append([])
            for element in state: 
                match operation:
                    case '+'  : out_sv[-1].append(element +  operand)
                    case '-'  : out_sv[-1].append(element -  operand)
                    case '*'  : out_sv[-1].append(element *  operand)
                    case '/'  : out_sv[-1].append(element /  operand)
                    case '**' : out_sv[-1].append(element ** operand)
    return out_sv

