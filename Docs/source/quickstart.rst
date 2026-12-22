Quick Start
===========

To get started quickly with TITAN, first run the install script

.. code-block:: console

   wget https://raw.githubusercontent.com/strath-ace/TITAN/rc_v02_atlas/install_titan.sh
   chmod +x install_titan.sh
   ./install_titan.sh

Make sure to add $TITAN_PATH to your environment variables!

Then run the following from your TITAN directory

.. code-block:: console

   conda activate titan
   python -m titan -c quickstart.cfg

To view the output of the simulation, peruse the .csv files in the newly-created simulation/Data directory.

You can also install `paraview <https://www.paraview.org/>`_ to view the .vtk sequences in the Postprocess and Surface_solution directories.


