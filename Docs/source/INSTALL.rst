TITAN Installation
===================

For automated installation run the install script provided.

.. code-block:: console

   wget https://raw.githubusercontent.com/strath-ace/TITAN/rc_v02_atlas/install_titan.sh
   chmod +x install_titan.sh
   ./install_titan.sh

Or for a more lightweight version of TITAN without Third Party modules.

.. code-block:: console

   wget https://raw.githubusercontent.com/strath-ace/TITAN/rc_v02_atlas/install_titan_lite.sh
   chmod +x install_titan_lite.sh
   ./install_titan_lite.sh

Finally add TITAN_PATH as environment variable, i.e. by adding to your .bashrc

.. code-block::
   
   EXPORT $TITAN_PATH='/home/path/to/TITAN/directory'

If you experience problems with this script you can follow the manual instructions below.

Start by cloning this repository:

.. code-block:: console

   git clone https://github.com/strath-ACE/TITAN -b rc_v02_atlas
   cd TITAN

To install TITAN, it is required to use an Anaconda environment. The required libraries are listed in the ``titan_env.yml`` file.

In order to install the required packages, the Anaconda environment can be created using:

.. code-block:: console

   conda env create --name titan --file titan_env.yml

If using an ARM architecture (i.e. Apple silicon) you will likely need to specify an alternate platform, e.g.:

.. code-block:: console

   conda env create --name titan --platform=osx-64 --file titan_env.yml

.. note::

   TITAN is developed for **Linux** first and foremost. You should **not expect perfect behaviour** on other operating systems.

TITAN can then be installed as a package in your environment:

.. code-block:: console

   conda activate titan
   pip install .


Optional Submodules
===================

Submodule installation is required if you wish to use the extended functionality of TITAN. First clone the git submodules:

.. code-block:: console

   git submodule update --init --recursive
   cd ./Executables


Mutation++
----------

The Mutation++ package is an optional method to compute the freestream conditions. The library can be compiled and installed as follows:

.. code-block:: console

   python mutation_patch.py
   cd ./mutationpp
   mkdir build
   cd build
   cmake .. -DCMAKE_BUILD_TYPE=Release
   make install
   cd ..
   pip install .


AMGio
-----

AMGio is a library that is required to perform mesh I/O for adaptation when running high-fidelity simulations. The installation can be particular depending on your gcc version. The following has been verified for gcc v14 and v15.

.. code-block:: console

   CFLAGS="-Wno-return-mismatch -Wno-implicit-function-declaration" pip install --config-settings editable_mode=compat -e amgio/su2gmf/
   ln -s ./amgio/su2gmf/su2_to_gmf.py ./su2_to_gmf.py
   ln -s ./amgio/su2gmf/gmf_to_su2.py ./gmf_to_su2.py


GRAM model
----------

TITAN has the capability to use the NASA-GRAM `<https://software.nasa.gov/software/MFS-33888-1>`_ to retrieve the atmospheric properties of Earth, Neptune and Uranus. The user needs to request NASA to use the atmospheric model.

Once the GRAM tool is compiled, the user needs to link the binaries, and place them in the Executables folder.


PATO
----

TITAN can use PATO for thermal response calculations. In order to do so one must create another conda environment named ``pato`` (case sensitive). Note that if the name is different TITAN will not be able to run PATO.

.. code-block:: console

   conda deactivate
   conda config --add channels conda-forge
   conda config --add channels pato.devel
   conda config --set channel_priority strict
   conda create -y --name pato -c conda-forge -c pato.devel pato
```


