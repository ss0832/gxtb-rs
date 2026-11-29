API interfaces
==============

The API reference is generated from the checked-out Python source files,
including type stubs, docstrings and result types. Building this site does
not import the installed package or execute its native extension.

Command-line interface
----------------------

See the :ref:`complete command-line reference <command-line-reference>`.
The CLI help is the snapshot recorded in the repository; generating the
site does not run the binary.

Native Python
-------------

See the :ref:`Python native API reference <python-native-api-reference>`
for signatures, result fields and usage notes for the public wrappers in
``gxtb_rs.gxtb_native``.

Compiled entry points
---------------------

The underlying extension provides ``calculate``, ``periodic_calculate``
and ``feature_registry``. The low-level signatures are available in the
`extension type stub <https://github.com/ss0832/gxtb-rs/blob/main/python/gxtb_rs/gxtb_rs.pyi>`_.
For the public Python interface and usage, consult the
:ref:`native API reference <python-native-api-reference>` and
:doc:`interfaces`.

ASE calculator
--------------

See the :ref:`ASE calculator reference <ase-calculator-reference>` for the
``GxTB`` constructor and methods. Inherited ASE functionality is documented
in the `ASE documentation <https://ase-lib.org/>`_.

Rust API
--------

See the `Rust source <https://github.com/ss0832/gxtb-rs/tree/main/src>`_
for the implementation and its documentation comments. The documentation-only
site does not generate or bundle Rustdoc HTML. The source links above point
to the main branch and may differ from the revision of this site.
