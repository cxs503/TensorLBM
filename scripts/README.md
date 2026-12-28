# Maintained workflow scripts

Use this directory for reusable simulation, data preparation, visualization and
developer workflow entry points. Repository-only static tools belong in `tools/`;
one-off research belongs in `development/experiments/<topic>/`.

New or substantially changed scripts should document purpose, dependencies,
invocation, inputs, output directory and hardware needs. Provide `--help` when
applicable, use configurable paths, and avoid `/root/...` or private checkout paths.
Running a script successfully does not mean its physical result is accepted.

Existing scripts are not all certified by this convention. Validate a script before
advertising it as maintained; do not bulk rename legacy diagnostics. Follow the
[development workflow](../docs/development_workflow.md) and
[layout policy](../docs/architecture/repository_layout.md).

SDAA case sweep drivers are cataloged with the [historical hardware
reports](../docs/sdaa_sweep/README.md).

The archived [octree sphere diagnostics](../development/verification/octree-sphere-diagnostics/README.md) list relocated scripts and the four retained compatibility blockers.

The [archived boundary-condition diagnostics](../development/verification/boundary-condition-diagnostics/README.md)
provide the current commands for the P48-N01 curved-wall calibration and Re = 100
channel versus far-field comparison.
