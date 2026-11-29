# Build the documentation site

The site can be generated without installing gxtb-rs or compiling the Rust
library. Use Python 3.11 or newer, Sphinx and MyST. The version displayed by
the site comes from `Cargo.toml` in the current checkout.

The existing reference generator reads Python source files and type stubs
with the standard-library `ast` module. It regenerates the Python and ASE
reference sections and reuses the recorded command-line help in
`docs/reference.md`. Neither the native extension nor ASE is imported.
The committed `docs/reference.md` must retain its CLI section markers.

## Local build

From the repository root, create an isolated documentation environment:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r docs/sphinx/requirements.txt
python tools/scripts/gen_reference_docs.py
python -m sphinx -T -W -n --keep-going -b html docs target/site
```

On Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1` instead of `. .venv/bin/activate`. The remaining
Python commands are the same.

Open `target/site/index.html` after a successful build. To preview the site
with its search assets over HTTP, run
`python -m http.server --bind 127.0.0.1 --directory target/site` and visit
`http://127.0.0.1:8000/`.

The source-only API generation updates `docs/reference.md` in the checkout.
Run `python tools/scripts/gen_reference_docs.py --check` to check that the
committed reference is current. This check does not validate whether the
recorded CLI help matches a newly compiled binary.

## Read the Docs

Connect the repository to Read the Docs and select the branch or tag to
build. The version 2 configuration installs only the documentation
requirements, regenerates the API reference in `pre_build`, and builds the
HTML with Sphinx. Sphinx warnings remain fatal.

No Rust toolchain, Cargo build, Rustdoc, Maturin, NumPy, ASE or installation
of gxtb-rs is required for the website. The repository must be accessible to
the Read the Docs project. The generated API reference is included in the
site, but live autodoc introspection and bundled Rustdoc HTML are not used.

## Refresh the CLI help or build Rustdoc separately

When CLI options change, a developer with a matching compiled binary can
refresh the recorded help outside the website build:

```sh
gxtb-rs --help-all > help.txt
python tools/scripts/gen_reference_docs.py --cli-help help.txt
```

Review and commit the updated `docs/reference.md`. The website reuses that
snapshot without running the binary.

Developers who need the full Rust API documentation may build it separately
with `cargo doc --locked --lib --no-deps`. This is not a site-build step.

References:

- [Read the Docs configuration version 2](https://docs.readthedocs.com/platform/stable/config-file/v2.html)
- [Read the Docs build customization](https://docs.readthedocs.com/platform/stable/build-customization.html)
- [MyST cross-references](https://myst-parser.readthedocs.io/en/latest/syntax/cross-referencing.html)
- [Cargo doc](https://doc.rust-lang.org/cargo/commands/cargo-doc.html)
