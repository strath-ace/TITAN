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
"""forces module."""
import numpy as np
from ..Dynamics.frames import R_W_from_B
from ..Dynamics import frames
from scipy.spatial.transform import Rotation as Rot
from ..Geometry.tetra import vol_tetra

def compute_aerodynamic_forces(titan, options):
    """Computes the aerodynamic forces in the wind frame
:param titan: TITAN simulation object.
:type titan: object
:param options: Options or configuration object.
:type options: Options
:return: Return value.
:rtype: Any"""

    if options.vehicle and options.vehicle.Cd:
        for assembly in titan.assembly:
            Aref = options.vehicle.Aref
            Cd = options.vehicle.Cd(assembly.freestream.mach)
            drag = 0.5 *  Aref * Cd * assembly.freestream.density * assembly.freestream.velocity ** 2

            assembly.wind_force.drag = drag

            #The statement below assumes the angle of attack to be always 0
            assembly.body_force.force = np.array([-drag, 0, 0])

            return np.array([-drag, 0, 0])

    else:
        for assembly in titan.assembly:

            force_facets = -assembly.aerothermo.pressure[:,None]*assembly.mesh.facet_normal+assembly.aerothermo.shear*np.linalg.norm(assembly.mesh.facet_normal, axis=1)[:,None]
            force = np.sum(force_facets, axis = 0)
            assembly.body_force.force = force
            assembly.body_force.force_facets = force_facets

            q = assembly.quaternion

            R_NED_from_W = frames.R_NED_from_W(fpa = assembly.trajectory.gamma, ha = assembly.trajectory.chi)
            R_ECEF_from_NED = frames.R_ECEF_from_NED(lat = assembly.trajectory.latitude, lon = assembly.trajectory.longitude)
            R_W_from_B_quat =  (R_ECEF_from_NED * R_NED_from_W).inv()*Rot.from_quat(q)

            #Applies a rotation matrix to change from Body frame to Wind Frame
            aerodynamic_forces = R_W_from_B_quat.apply(force)*[-1,1,-1]#christie: NED body frame?

            assembly.wind_force.drag      = aerodynamic_forces[0]
            assembly.wind_force.crosswind = aerodynamic_forces[1]
            assembly.wind_force.lift      = aerodynamic_forces[2]

    # It's neater for state equation implementation if we get forces returned directly
    return force

def compute_aerodynamic_moments(titan, options):
    """Computes the aerodynamic moments in the wind Body frame
:param titan: TITAN simulation object.
:type titan: object
:param options: Options or configuration object.
:type options: Options"""

    #Computed on the Body Frame

    for assembly in titan.assembly:

        Moment = np.zeros((len(assembly.mesh.facets),3))

        #TODO missing skin friction
        force_facets = -assembly.aerothermo.pressure[:,None]*assembly.mesh.facet_normal+assembly.aerothermo.shear*np.linalg.norm(assembly.mesh.facet_normal, axis=1)[:,None]

        dist = (assembly.mesh.facet_COG[:]-assembly.COG)
        Moment[:,0] = (force_facets[:,2] * dist[:,1] - force_facets[:,1] * dist[:,2]) 
        Moment[:,1] = (force_facets[:,0] * dist[:,2] - force_facets[:,2] * dist[:,0]) 
        Moment[:,2] = (force_facets[:,1] * dist[:,0] - force_facets[:,0] * dist[:,1]) 

        moment = np.sum(Moment, axis = 0)

        assembly.body_force.moment = moment


#Compute inertial forces for FEniCS
def compute_inertial_forces(assembly, options):
    """Computes the inertial forces in the Body Frame
:param assembly: Assembly object to process.
:type assembly: object
:param options: Options or configuration object.
:type options: Options
:return: Return value.
:rtype: Any"""

    elements = assembly.mesh.vol_elements
    coords = assembly.mesh.vol_coords

    #Computes the voolume and mass of each tetra
    vol = vol_tetra(coords[elements[:, 0]], coords[elements[:, 1]], coords[elements[:, 2]], coords[elements[:, 3]])
    mass = vol * assembly.mesh.vol_density

    # assigning to each vertex 1/4 of the mass of all tetrahedra they belong to
    mass_vertex = np.zeros((coords.shape[0],1))

    for k in range(4):
        np.add.at(mass_vertex, (elements[:,k],0), mass/4)

    angle_vel = np.array([assembly.roll_vel, assembly.pitch_vel, assembly.yaw_vel])
    r_dist = coords - assembly.COG

    #Computes the centrigual acceleration wth respect to the Center of Mass of the assembly
    acc_centrifugal = -np.cross(angle_vel, np.cross(angle_vel, r_dist))

    inertial_loads = mass_vertex * acc_centrifugal

    return inertial_loads


def compute_coefficients(todo):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param todo: Value for todo.
:type todo: Any"""
    pass
