# Repository layout

- [Project article](ARTICLE.md) describes the MLX implementation. [Training media](media/) holds the GIFs shown in the main README.
- [Scene launchers](../scripts/) run the root-level training entry points with preset arguments. Run them from the repository root.
- [MLX](../mlx_gs/) and [PyTorch](../torch_gs/) contain the renderer and training implementations. Build scripts and Python entry points are at the repository root.
- [Standard tests](../tests/) cover the main checkout. [Engineering experiments](../Testing/README.md) documents how tracked experiment code and evidence are organized.

Local datasets and run outputs use the data and results directories. A local workspace may also contain Archive, Duplicates, Phases, and Scenes for archived files, duplicate copies, Git worktrees, and shared scene inputs.

## Evidence and storage

GitHub is the definitive project repository. Track source, tests, experiment runners, reports, qualification manifests, audit results, checksums, and reproduction instructions. Keep historical evidence at its published paths. Use the [qualification index](QUALIFICATION_INDEX.md) and [branch registry](BRANCH_REGISTRY.md) to find it.

Keep datasets, private checkpoints, model binaries, private wheels, build products, and large temporary experiment outputs in appropriate local storage. Record provenance and artifact checksums in public reports when disclosure is permitted. Preserve existing qualification snapshots, including byte-identical copies at distinct audited paths.

See the [project status](PROJECT_STATUS.md), [qualification index](QUALIFICATION_INDEX.md), [branch registry](BRANCH_REGISTRY.md), and [published milestone tags](MILESTONE_TAG_PROPOSAL.md).

See the [local workspace policy](LOCAL_WORKSPACE.md) for checkout, artifact, and recovery practices.
