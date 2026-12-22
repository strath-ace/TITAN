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

"""Module for interfacing methods for sampling with the TITAN simulation."""
import numpy as np
import yaml
import pandas as pd
from collections.abc import MutableSequence
import pathlib
try: from yaml import CLoader as Loader
except: from yaml import Loader

from . import mappings as ma
class UQMapper(MutableSequence):
    """UQMapper."""
    ## Once approprUQ Mapper
    def __init__(self, titan, options):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param titan: TITAN simulation object.
:type titan: object
:param options: Options or configuration object.
:type options: Options"""
        self.parameters = []
        self.samplers = []
        self.parse_uq_yaml(titan, options.uncertainty.yaml)
        self.callback_flags   = {}
        self.output_dict     = None
        for key in ma.callbacks.keys(): self.callback_flags[key] = False

    def __getitem__(self, idx : int):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param idx: Value for idx.
:type idx: Any
:return: Return value.
:rtype: Any"""
        return self.parameters[idx]

    def __setitem__(self, idx : int, parameter_data):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param idx: Value for idx.
:type idx: Any
:param parameter_data: Value for parameter data.
:type parameter_data: Any"""
        try: 
            self.parameters[idx] = UQMapObject(*parameter_data)
            self.parameters[idx].id = idx
        except Exception as e: 
            raise Exception('Error setting UQ parameter {} with error: {}'.format(idx,e))

    def __delitem__(self, idx : int):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param idx: Value for idx.
:type idx: Any"""
        del self.parameters[idx]

    def __len__(self):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:return: Return value.
:rtype: Any"""
        return len(self.parameters)

    def insert(self, idx : int, parameter_data):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param idx: Value for idx.
:type idx: Any
:param parameter_data: Value for parameter data.
:type parameter_data: Any"""
        try: 
            self.parameters.insert(idx,UQMapObject(*parameter_data))
            for i_param, param in enumerate(self.parameters): param.id = i_param
        except Exception as e: 
            raise Exception('Error setting UQ parameter {} with error: {}'.format(idx,e))
        
    def parse_uq_yaml(self, titan, filepath):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param titan: TITAN simulation object.
:type titan: object
:param filepath: Path to the relevant file.
:type filepath: str"""
        with open(str(pathlib.Path(filepath).resolve()),'r') as f: uq_yaml = yaml.load(f,Loader)

        parameters = uq_yaml['parameters']
        distributions_dict = uq_yaml['distributions']
        self.output_dict = uq_yaml['outputs']
        for param, code in parameters.items():
            comp_check = [comp_param in param for comp_param in ma.library_addresses[ma.component_address]]
            if np.any(comp_check):
                parameter_type = ma.library_addresses[ma.component_address][comp_check.index(True)]
                component_name = param.split(parameter_type)[-1]
                component_index = ma.get_component_index_from_name(component_name,titan,code[0])
                address = ma.component_address(code[0],component_index)
                assignment = ma.library_assignments[parameter_type]
            else:
                ma.library_check(param)
                for section, sec_attrs in ma.library_addresses.items():
                    if param in sec_attrs: 
                        address = section(code[0])
                        assignment = ma.library_assignments[param]
                        break
            callback_flags = [param in cb for cb in list(ma.callbacks.values())]
            self.append([param, address, assignment, code, callback_flags])

            for i_distri, distri in distributions_dict.items():
                distri_name = list(distri.keys())[0]
                if distri_name not in ma.available_distris.keys(): 
                    raise Exception('Could not find distribution {}'.format(distri_name))
                self.samplers.append(ma.available_distris[distri_name](**distri[distri_name]))


    def map_from_seed(self, seed, titan, options):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
        :param seed: Value for seed.
        :type seed: Any
        :param titan: TITAN simulation object.
        :type titan: object
        :param options: Options or configuration object.
        :type options: Options
        :return: Return value.
        :rtype: Any"""

        self.state_info = {}
        self.state_info['seed'] = seed
        titan.rng = np.random.RandomState(seed)

        sample_out = self.get_vector_from_seed(seed)
        self.map_from_vector(sample_out, titan, options)
        return self.state_info

    def map_domain(self, titan, options, domain_vector : list):
        """Maps from a vector in the domain [-1,1]^N to the dimensional domain.
        For correct functionality the distributions must have a well defined support

        :param titan: TITAN simulation object.
        :type titan: AssemblyList
        :param options: Options or configuration object.
        :type options: Options
        :return: Info on the current simulation state
        :rtype: Dict"""

        self.state_info = {}
        self.state_info['seed'] = str(domain_vector).strip('[]')
        support_out = self.get_support_from_samplers()
        dimensional_vector = []
        for domain_vec, bounds in zip(domain_vector,support_out):
            centre = 0.5*(bounds[1]+bounds[0])
            halfwidth = bounds[1] - centre

            dimensional_vector.append([centre + domain_vec*halfwidth])

        self.map_from_vector(dimensional_vector, titan, options)
        return self.state_info

    def get_vector_from_seed(self, seed : int) -> list[np.ndarray]:
        """Samples from the set of distributions to create a parameter vector,
        :param seed: Input seed
        :type seed: int
        :return: sample vector
        :rtype: list[np.ndarray]
        """
        sample_out = []
        
        for sam in self.samplers:
            sam.random_state = np.random.RandomState(seed)
            sample_out.append(np.atleast_1d(sam.rvs()))
        return sample_out

    def get_support_from_samplers(self) -> list[np.ndarray]:
        sample_out = []

        for sam in self.samplers:
            sample_out.append(np.atleast_1d(sam.support()))
        return sample_out

    def map_from_vector(self, vector : np.ndarray, titan, options):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
        :param vector: _description_
        :type vector: np.ndarray
        :param titan: Object of class AssemblyList
        :type titan: _type_
        :param options: _description_
        :type options: _type_
        """
        assem_ids = [[] for _ in range(len(self.callback_flags))]

        for param in self.parameters:

            param.assign(vector[param.code[1]][param.code[2]], titan, options)
            self.state_info[param.name] = vector[param.code[1]][param.code[2]]

            i_cb = 0
            for do_cb, cb in zip(param.callback, list(self.callback_flags.keys())): 
                if do_cb: 
                    self.callback_flags[cb] = True
                    assem_ids[i_cb].append(param.code[0])
                i_cb += 1
        i_cb = 0
        for func, flag in self.callback_flags.items():
            if flag: func(titan, options, np.unique(assem_ids[i_cb]))
            i_cb += 1
            
class UQMapObject():
    """UQMapObject."""
    def __init__(self, param_name, param_object, param_assign_loc, code, callback = None):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
        :param param_name: Value for param name.
        :type param_name: Any
        :param param_object: Value for param object.
        :type param_object: Any
        :param param_assign_loc: Value for param assign loc.
        :type param_assign_loc: Any
        :param code: Value for code.
        :type code: Any
        :param callback: Value for callback.
        :type callback: Any"""
        self.name = param_name
        self.assign_obj = param_object
        self.assign_location = param_assign_loc
        self.id = -1
        self.callback = callback
        self.code = code
    
    def resolve_object(self, titan, options):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param titan: TITAN simulation object.
:type titan: object
:param options: Options or configuration object.
:type options: Options"""
        if isinstance(self.assign_obj, str):
            address_steps = self.assign_obj.split(',')
            return_obj = titan if 'titan' in address_steps[0].lower() else options
            for step in address_steps[1:]:
                instructions = step.split(';')
                match instructions[0]:
                    case 'attr': return_obj = getattr(return_obj, instructions[1])
                    case 'index': return_obj = return_obj[int(instructions[1])]
                    case 'key': return_obj = return_obj[instructions[1]]
            self.assign_obj =  return_obj
    
    def assign(self, value, titan, options):
        """Documentation is still a WIP, please send Tommy a grumpy email if you see this.

        :param value: Numeric value for value.
        :type value: float
        :param titan: TITAN simulation object.
        :type titan: object
        :param options: Options or configuration object.
        :type options: Options"""
        self.resolve_object(titan,options)
        if len(self.assign_location)>1: 
            new_value = getattr(self.assign_obj,self.assign_location[0])
            new_value[self.assign_location[1]] = value
        else: new_value = value
        setattr(self.assign_obj,self.assign_location[0], new_value)

def report_outputs_from_csv(output_folder, output_dict, all_components, write=True):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.

    :param output_folder: Value for output folder.
    :type output_folder: Any
    :param output_dict: Dictionary of output.
    :type output_dict: dict
    :param all_components: Value for all components.
    :type all_components: Any
    :param write: Value for write.
    :type write: Any
    :return: Return value.
    :rtype: Any"""
    data = pd.read_csv(output_folder+'/Data/data.csv')
    assembly_data = pd.read_csv(output_folder+'/Data/data_assembly.csv')
    geo_path = all_components[0].rsplit('/', maxsplit=1)[0]+'/'
    name_list = []
    quantity_map = {}

    if output_dict == 'demise':
        quantities = ['Altitude','Mass','Tmax']
        component_map = get_component_map(assembly_data, all_components)
        for quant in quantities: quantity_map[quant] = component_map

    elif output_dict == 'risk':
        quantities = ['Altitude','Latitude','Longitude','Velocity','Mass', 'Kinetic_energy','Lref']
        component_map = get_survivors_map(data, assembly_data)
        for quant in quantities: quantity_map[quant] = component_map

    else: 
        for quant, component_list in output_dict.items():
            if isinstance(component_list, str):
                if component_list=='all':
                    component_map = get_component_map(assembly_data, all_components)

                elif component_list=='survivors':
                    component_map = get_survivors_map(data, assembly_data)

                else: 
                    component_map = get_component_map(assembly_data, [geo_path+component_list])

            elif isinstance(component_list, list): 
                comp_paths = [geo_path+comp for comp in component_list]
                component_map = get_component_map(assembly_data, comp_paths)

            else: 
                raise Exception('Could not process {} as a component list'.format(component_list))
            
            quantity_map[quant] = component_map
    
    last_data = data.sort_values('Iter',ascending=False)[['Assembly_ID']+list(quantity_map.keys())]
    last_data = last_data.drop_duplicates(subset='Assembly_ID')

    header = []
    values = []
    for quant, component_map in quantity_map.items():
        for component_path, assembly_id in component_map.items():
            comp_name = component_path.rsplit('/',maxsplit=1)[1].rsplit('.',maxsplit=1)[0]
            value = float(last_data[last_data['Assembly_ID']==assembly_id][quant].iloc[0])
            header.append(quant + '_' + comp_name)
            values.append(str(value))
    if write:
        str_header = ','.join(header)+'\n'
        str_values = ','.join(values)+'\n'
        with open(output_folder+'/QoI.csv','w') as f:
            f.write(str_header)
            f.write(str_values)
    return header, values

def get_survivors_map(data, assembly_data, filter_alt=1000):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param data: Value for data.
:type data: Any
:param assembly_data: Value for assembly data.
:type assembly_data: Any
:param filter_alt: Value for filter alt.
:type filter_alt: Any
:return: Return value.
:rtype: Any"""
    last_obj_data = assembly_data.sort_values('Iter',ascending=False).drop_duplicates(subset='Obj_name')
    last_obj_data = last_obj_data[['Assembly_ID','Obj_name']]
    alt_data = data[['Iter', 'Assembly_ID', 'Altitude']]

    survivor_assembly_ids = alt_data[alt_data['Altitude']<filter_alt]['Assembly_ID']
    survivor_assembly_ids = pd.unique(survivor_assembly_ids)

    survivors = last_obj_data[last_obj_data['Assembly_ID'].isin(survivor_assembly_ids)]
    #survivors_list = list(pd.unique(survivors['Obj_name']))

    survivor_map = survivors.set_index('Obj_name')['Assembly_ID'].to_dict()
    #if len(survivor_map.keys())==0: raise Exception('No surviving components')
    return survivor_map

def get_component_map(assembly_data, component_list):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param assembly_data: Value for assembly data.
:type assembly_data: Any
:param component_list: List of component.
:type component_list: list
:return: Return value.
:rtype: Any"""
    last_obj_data = assembly_data.sort_values('Iter',ascending=False).drop_duplicates(subset='Obj_name')
    last_obj_data = last_obj_data[last_obj_data['Obj_name'].isin(component_list)]

    return last_obj_data.set_index('Obj_name')['Assembly_ID'].to_dict()

def collate_QoI(seedlist, base_folder, campaign_seed = 0, subfolder_name='MC_'):
    """Documentation is still a WIP, please send Tommy a grumpy email if you see this.
:param seedlist: List of seedlist.
:type seedlist: list
:param base_folder: Value for base folder.
:type base_folder: Any
:param campaign_seed: Value for campaign seed.
:type campaign_seed: Any"""
    root_df = pd.DataFrame()
    for i_sample, seed in enumerate(seedlist):
        try: 
            csv_path = base_folder+'/Campaign_{}/{}{}/QoI.csv'.format(campaign_seed, subfolder_name, i_sample)
            df = pd.read_csv(str(pathlib.Path(csv_path).resolve()))
            root_df = pd.concat([root_df,df])
        except Exception as e: print('Error retrieving result {}: {}'.format(i_sample,e))
    output_path = base_folder+'/Campaign_{}/QoI.csv'.format(campaign_seed)
    root_df.to_csv(str(pathlib.Path(output_path).resolve()))
