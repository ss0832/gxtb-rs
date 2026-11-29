API interfaces
==============

The generated reference includes :ref:`command-line help <command-line-reference>`,
:ref:`typed Python signatures and result fields <python-native-api-reference>`
and :ref:`ASE settings and methods <ase-calculator-reference>`. The Python
and ASE objects below are documented from the installed package.

The compiled library also provides the
`Rust API reference <rust-api/gxtb_rs/index.html>`_.

Native Python
-------------

.. automodule:: gxtb_rs.gxtb_native
   :members:
   :imported-members:

Compiled entry points
---------------------

.. autofunction:: gxtb_rs.gxtb_rs.calculate
.. autofunction:: gxtb_rs.gxtb_rs.periodic_calculate
.. autofunction:: gxtb_rs.gxtb_rs.feature_registry

ASE calculator
--------------

.. autoclass:: gxtb_rs.gxtb_ase.GxTB
   :members:
   :inherited-members: Calculator, BaseCalculator, GetPropertiesMixin

