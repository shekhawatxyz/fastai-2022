# Colab audit log

[Lesson index and execution status](LESSONS.md)

The audit uses a fresh Colab runtime for each notebook and Google's official Colab CLI 0.8.1 with `colab exec`. A completed run must reach the final code cell and have no unexpected notebook errors. The CLI can write an output file after a failed or interrupted run, so the presence of that file alone is insufficient. When a run passes, the audit copies its outputs into the course notebook while preserving the notebook's source and lesson order. [Official Colab CLI](https://github.com/googlecolab/google-colab-cli)

## Observed failures and fixes

| Notebook | Evidence | Cause and change | Verification |
| --- | --- | --- | --- |
| Lessons 5–6, Titanic notebooks `05`, `06`, `07` | Fresh execution hit the missing Kaggle setup path in `05` and raised `NameError: name 'exit' is not defined`. | A fresh runtime lacks the automatically mounted Kaggle inputs. The setup accepts the original competition ZIP or a Colab Kaggle token. The linear notebook also handles current pandas dummy-column dtypes and SymPy-generated expressions. | All three completed on fresh CPUs with the official ZIP preloaded. Outputs saved. `05` reached 82.58% validation accuracy. |
| Part 2 `01_matmul`, `03_backprop`, `04_minibatch_training` | The original MNIST archive URL returned HTTP 404 in `03`. `04` assumed the archive was already on disk. | Use Michael Nielsen's working mirror of the same MNIST pickle and fetch it when missing. | `01` passed 141 code cells on T4, including the Numba CUDA kernel. `03` and `04` passed 50 and 117 code cells on CPU. Outputs saved. |
| Part 2 `05_datasets`, `08_autoencoder`, `09_learner`, `10_activations` | `HfUriError: Repository id must be 'namespace/name', got 'fashion_mnist'`. | The current Hub client requires the namespaced repository ID. Use `zalando-datasets/fashion_mnist` for the same dataset. | `08` passed on fresh CPU. `05` retest pending. `09` and `10` reached their last library export step on T4. |
| Part 2 `09_learner`, `10_activations` | `ModuleNotFoundError: No module named 'miniai'` at startup in `09`. After setup was added, both notebooks reached `ModuleNotFoundError: No module named 'nbdev'` in the last cell. | Load the course's own `miniai` modules. Limit the nbdev export to a course checkout, where it can regenerate the library. | Training outputs recovered from the two T4 runs. Fresh reruns pending. |
| Lessons 9–10, Stable Diffusion | The CLI reached the last cell and exited successfully. The later output download returned `File or directory not found`, and the CLI had pruned the expired runtime. | The setup pins Diffusers and Transformers, uses the public v1.4 weights, and updates the inference callback. Subsequent audit runs export outputs directly through the CLI. | Completed on fresh T4. Upstream outputs remain in the notebook. |
| Lesson 9A, Stable Diffusion Deep Dive | `curl: (22) The requested URL returned error: 403`, followed by `FileNotFoundError` for `macaw.jpg` after the first generation. | The image host blocks scripted requests. Use the same 512×512 image from the saved output of the pinned upstream notebook. The setup also updates the example's CLIP causal mask and downloads the original bird-style embedding. | Initial T4 run stopped at the image. Fresh retest pending. |
| Lesson 6, first Road to the Top notebook | The CLI downloaded the official 1,093,378,623-byte competition ZIP. The first T4 run was interrupted at code cell 7 of 20. The last run reached training at code cell 11 of 20 before the audit stopped. | The notebooks can use a preloaded ZIP or an authorized Kaggle account. Competition submission and notebook publishing cells are preserved as comments. | Fresh retest pending. |
| Part 1 Collaborative Filtering Deep Dive and Fastbook Chapters 4 and 8 | Colab returned HTTP 503 during CPU allocation. The last Chapter 8 attempt stopped at Google authorization. | Allocation failed before a notebook kernel started. The notebooks completed locally, and the book setup omits the interactive Drive mount. | Colab verification pending. |
| Fastbook Chapter 9, Tabular Modeling | The authenticated Kaggle download of Blue Book for Bulldozers returned HTTP 403. | The original competition is closed. The original chapter and its outputs are preserved. A public course mirror with matching file sizes was identified for a follow-up. | Pending. |
| Audit output handling | One successful CLI execution of the Titanic framework notebook initially triggered `AssertionError: source` in the output-copy step. | The CLI serialized cell source differently. The notebook source was checked before retaining the outputs. | Framework notebook passed on fresh CPU and its outputs are saved. |

[Stable Diffusion source revision](https://github.com/fastai/diffusion-nbs/tree/f565e05aae20b3c0cf958de29c21776572e38505) · [Fashion-MNIST dataset](https://huggingface.co/datasets/zalando-datasets/fashion_mnist) · [Blue Book public course mirror](https://dev.mrdbourke.com/zero-to-mastery-ml/end-to-end-bluebook-bulldozer-price-regression-v2/)

## Pending prerequisites

- The original Tiny textual-inversion checkpoint is local to the authors' training run. The prepared inference notebook can still use that checkpoint if supplied, and uses the course's published bird-style embedding otherwise. Fresh execution is pending.
- Several late Part 2 notebooks load checkpoints created in earlier lessons. For example, `18_fid` uses the augmentation model from `14_augment` and the diffusion model from `17_DDPM_v2`. `25_superres` uses a classifier from `24_imgnet_tiny` and expects a saved super-resolution model. The repository has the upstream notebooks and their saved outputs.
- The Lesson 25 audio Colab is linked at its original location. The published notebook has no stated redistribution license.

## Compatibility work awaiting execution

- `11_initializing` through `14_augment` now select the namespaced Fashion-MNIST dataset, load the course's `miniai` package, and keep nbdev export scoped to the checkout.
- The standalone diffusion and style notebooks install their direct dependencies without replacing Colab's PyTorch. `15_DDPM` and `17_DDPM_v2` explicitly reload the locally produced full-model checkpoints. `21_cifar10_and_wandb` uses the current dataset ID and defaults to offline experiment logging.
- `29_vae` uses the runtime's CUDA device instead of assuming a second GPU. The two supplemental DDPM notebooks use the current course callback interface. The upstream profiler output already shows a CUDA out-of-memory error at sampling. The callback-chain and learner-dictionary fragments still need the historical callback code or notebook state they demonstrate.

## Shutdown

Both audit queues were stopped. The CLI terminated the remaining T4 and the pre-existing CPU assignment. A final `colab sessions` returned `No active sessions found on server.`
