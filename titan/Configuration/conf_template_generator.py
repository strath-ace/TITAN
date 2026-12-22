import os
import datetime as dt

if __name__=='__main__':
    with open(os.path.expandvars('$TITAN_PATH/titan/Configuration/configuration.py'),'r') as f:
        lines = f.readlines()

    doc_dict = {}
    add_docstring = ''
    for line in lines:
        if '<cfg_option>' in line:
            add_docstring = line.split('>')[-1].strip('\n').rstrip()
        elif not add_docstring=='':
            #options.write_surface_solutions = get_config_value(configParser, True, 'Options','Surface_solutions', 'boolean' )
            
            name    = line.split('=')[0].strip(' ')
            entries = line.split('(')[-1].strip(')\n').split(',')
            shift = -1 if 'custom' in line else 0
            default = ','.join([ent.strip(" '") for ent in entries[1:-3+shift]])
            section = entries[-3 + shift].strip(" '")
            label = entries[-2 + shift].strip(" '")
            datatype = entries[-1].strip(" '")
            if not section in list(doc_dict.keys()): doc_dict[section] = {}
            dstring = add_docstring
            if not 'options.' in default: dstring += ', defaults to ' + default
            
            doc_dict[section][name] = {'docstring' : '# [' +  datatype + '] : '+dstring + '\n',
                                       'entry' : label + ' = ' + default + '\n\n'}

            add_docstring = ''

    out_lines = ['# TITAN Config Template: generated on {}\n'.format(dt.datetime.now())]
    out_lines.append('# [NOT YET VERIFIED] Verified by __________\n')
    out_lines.append('\n')
    for section, options in doc_dict.items():
        out_lines.append('['+section+']\n')
        out_lines.append('################################################################################################\n\n')
        for entry, details in options.items():
            out_lines.append(details['docstring'])
            out_lines.append(details['entry'])

    [print(out) for out in out_lines]
    with open(os.path.expandvars('$TITAN_PATH/Config_template.cfg'),'w') as f: f.writelines(out_lines)