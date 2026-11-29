# Build the documentation site

Use Python 3.11 or newer and a Rust toolchain supported by the package.
The site reads the repository's Markdown guides and imports the compiled
Python extension and ASE calculator. Its generated reference combines live
CLI help with the source signatures and result types. Rustdoc is built from
the public library and included in the HTML.

From the project root, create an isolated environment and install the
documentation tools and the local package with its ASE extra.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r docs/sphinx/requirements.txt '.[ase]'
RUSTDOCFLAGS="-D warnings" cargo doc --locked --lib --no-deps --target-dir target/site-rust
python -m sphinx -W -n --keep-going -b html docs target/site
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell and set
`$env:RUSTDOCFLAGS = '-D warnings'` before the Cargo command. Open
`target/site/index.html` after a successful build.
To preview the site with its search assets over HTTP, run
`python -m http.server --bind 127.0.0.1 --directory target/site` and visit
`http://127.0.0.1:8000/`.

## Read the Docs

Connect the repository to Read the Docs and select the branch or tag to
build. The version 2 configuration selects Python and Rust, installs the
checkout with ASE, and builds Rustdoc before Sphinx. Site builds use the
checkout under documentation, so the setup works before publication to
PyPI. The repository must be accessible to the Read the Docs project.

- [Read the Docs configuration version 2](https://docs.readthedocs.com/platform/stable/config-file/v2.html)
- [Sphinx autodoc](https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html)
- [MyST cross-references](https://myst-parser.readthedocs.io/en/latest/syntax/cross-referencing.html)
- [Cargo doc](https://doc.rust-lang.org/cargo/commands/cargo-doc.html)

