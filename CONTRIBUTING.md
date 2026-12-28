# Contributing

For a bug report, provide the recipe, package versions, device type and a minimal example using generated inputs. Remove private paths, credentials, data samples and model artifacts.

Keep optimizer changes separate from training recipe changes. Include tests for the affected equation, tensor shapes and boundary cases. Run `python -m unittest -v` and a CPU smoke run for each affected workload. Describe any change to the reported metrics or checkpoint selection.

Identify the source and license of third-party contributions. Only submit material you have permission to share. Follow the [code of conduct](CODE_OF_CONDUCT.md).
