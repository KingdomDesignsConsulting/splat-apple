# Repository layout

- [Project article](ARTICLE.md) describes the MLX implementation. [Training media](media/) holds the GIFs shown in the main README.
- [Scene launchers](../scripts/) run the root-level training entry points with preset arguments. Run them from the repository root.
- [MLX](../mlx_gs/) and [PyTorch](../torch_gs/) contain the renderer and training implementations. Build scripts and Python entry points are at the repository root.
- [Standard tests](../tests/) cover the main checkout. [Engineering experiments](../Testing/README.md) documents how tracked experiment code and evidence are organized.

Local datasets and run outputs use the data and results directories. A local workspace may also contain Archive, Duplicates, Phases, and Scenes for archived files, duplicate copies, Git worktrees, and shared scene inputs.
