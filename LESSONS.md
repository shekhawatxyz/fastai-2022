# fast.ai 2022 notebook index

This index follows the official course from Lesson 5 through Lesson 25. Open the notebook links in Colab. Saved outputs let you read a notebook without running its training cells again.

**Passed** means the notebook completed on a fresh runtime through the official Colab CLI. **Pending** means there is no verified complete Colab run. Existing outputs may come from the upstream course. The Colab status describes the run for the version in this repository.

To rerun a notebook, open its Colab link and select the runtime type recorded below. Use a fresh runtime when verifying from the first cell. For CLI runs, `colab exec -s NAME -f PATH.ipynb` writes an adjacent `*_output.ipynb` file. `colab stop -s NAME` deletes the named runtime. [Official Colab CLI](https://github.com/googlecolab/google-colab-cli)

[Audit log with failure evidence and fixes](AUDIT.md)

## Part 1

### 5 · From-scratch model

[Official lecture and resources](https://course.fast.ai/Lessons/lesson5.html)

- [Linear model and neural net from scratch](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part1/05-linear-model-and-neural-net-from-scratch.ipynb) · Passed all 75 code cells on a fresh Colab CPU with the official Titanic ZIP preloaded. Outputs saved. Validation accuracy was 82.58%.
- [Why you should use a framework](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part1/06-why-you-should-use-a-framework.ipynb) · Passed all 18 code cells on a fresh Colab CPU with the official Titanic ZIP preloaded. Outputs saved.
- [How random forests really work](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part1/07-how-random-forests-really-work.ipynb) · Passed all 44 code cells on a fresh Colab CPU with the official Titanic ZIP preloaded. Outputs saved.
- [Book chapter 4 · Under the Hood](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/fastbook/04_mnist_basics.ipynb) · Pending. Colab CPU provisioning returned HTTP 503. Local execution completed.
- [Book chapter 9 · Tabular Modeling](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/fastbook/09_tabular.ipynb) · Pending. The original authenticated Kaggle download returned HTTP 403.

### 6 · Random forests

[Official lecture and resources](https://course.fast.ai/Lessons/lesson6.html)

- [How random forests really work](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part1/07-how-random-forests-really-work.ipynb) · Passed all 44 code cells on a fresh Colab CPU with the official Titanic ZIP preloaded. Outputs saved.
- [Road to the Top, part 1](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part1/08-first-steps-road-to-the-top-part-1.ipynb) · Pending. Downloaded the official data on T4. The audit was stopped during training at code cell 11 of 20.
- [Road to the Top, part 2](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part1/09-small-models-road-to-the-top-part-2.ipynb) · Pending Colab verification.
- [Book chapter 9 · Tabular Modeling](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/fastbook/09_tabular.ipynb) · Pending. The original authenticated Kaggle download returned HTTP 403.

### 7 · Collaborative filtering

[Official lecture and resources](https://course.fast.ai/Lessons/lesson7.html)

- [Road to the Top, part 3](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part1/10-scaling-up-road-to-the-top-part-3.ipynb) · Pending Colab verification.
- [Road to the Top, part 4](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part1/11-multi-target-road-to-the-top-part-4.ipynb) · Pending Colab verification.
- [Book chapter 8 · Collaborative Filtering](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/fastbook/08_collab.ipynb) · Pending. CPU allocation returned HTTP 503. The retry stopped at Google authorization. Local execution completed.
- [Collaborative Filtering Deep Dive](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part1/12-collaborative-filtering-deep-dive.ipynb) · Pending. Colab CPU provisioning returned HTTP 503. Local execution completed. [Official Kaggle source](https://www.kaggle.com/code/jhoward/collaborative-filtering-deep-dive/notebook)

### 8 · Convolutions (CNNs)

[Official lecture and resources](https://course.fast.ai/Lessons/lesson8.html)

- [Book chapter 13 · Convolutional Neural Networks](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/fastbook/13_convolutions.ipynb) · Pending Colab verification.
- [Collaborative Filtering Deep Dive](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part1/12-collaborative-filtering-deep-dive.ipynb) · Pending. Colab CPU provisioning returned HTTP 503. Local execution completed. [Official Kaggle source](https://www.kaggle.com/code/jhoward/collaborative-filtering-deep-dive/notebook)

## Part 2

The Part 2 course repository matches all 44 notebook paths in the audited upstream revision. The Lesson 9 notebooks come from the separate diffusion repository. [Part 2 upstream revision](https://github.com/fastai/course22p2/tree/df9323235bc395b5c2f58a3d08b83761947b9b93/nbs) · [Diffusion notebooks upstream revision](https://github.com/fastai/diffusion-nbs/tree/f565e05aae20b3c0cf958de29c21776572e38505)

### 9 · Stable Diffusion

[Official lecture and resources](https://course.fast.ai/Lessons/lesson9.html)

- [stable_diffusion](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/lesson09/stable_diffusion.ipynb) · Completed on a fresh Colab T4. The runtime expired before export, so the notebook retains upstream outputs.
- [textual_inversion_inference](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/lesson09/textual_inversion_inference.ipynb) · Pending Colab verification.

### 9A · Stable Diffusion Deep Dive

- [stable_diffusion_deep_dive](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/lesson09/stable_diffusion_deep_dive.ipynb) · Pending retest. Initial T4 run hit HTTP 403 at the original image host.

### 9B · The Math of Diffusion

The official resources list the bonus lecture, lesson notes and papers. [Official lesson discussion](https://forums.fast.ai/t/lesson-9b-math-of-diffusion/101077)


### 10 · Diving Deeper

[Official lecture and resources](https://course.fast.ai/Lessons/lesson10.html)

- [stable_diffusion](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/lesson09/stable_diffusion.ipynb) · Completed on a fresh Colab T4. The runtime expired before export, so the notebook retains upstream outputs.

### 11 · Matrix multiplication

[Official lecture and resources](https://course.fast.ai/Lessons/lesson11.html)

- [01_matmul](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/01_matmul.ipynb) · Passed all 141 code cells on fresh Colab T4, including the Numba CUDA kernel. Outputs saved.

### 12 · Mean shift clustering

[Official lecture and resources](https://course.fast.ai/Lessons/lesson12.html)

- [02_meanshift](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/02_meanshift.ipynb) · Passed all 54 code cells on fresh Colab T4. Outputs saved.

### 13 · Backpropagation & MLP

[Official lecture and resources](https://course.fast.ai/Lessons/lesson13.html)

- [03_backprop](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/03_backprop.ipynb) · Passed all 50 code cells on fresh CPU. Outputs saved.

### 14 · Backpropagation

[Official lecture and resources](https://course.fast.ai/Lessons/lesson14.html)

- [03_backprop](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/03_backprop.ipynb) · Passed all 50 code cells on fresh CPU. Outputs saved.
- [04_minibatch_training](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/04_minibatch_training.ipynb) · Passed all 117 code cells on fresh Colab CPU. Outputs saved.
- [05_datasets](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/05_datasets.ipynb) · Pending retest. Initial CPU run failed on the old Hugging Face dataset alias.
- [06_foundations](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/06_foundations.ipynb) · Passed all 51 code cells on fresh Colab CPU. Outputs saved.

### 15 · Autoencoders

[Official lecture and resources](https://course.fast.ai/Lessons/lesson15.html)

- [07_convolutions](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/07_convolutions.ipynb) · Passed all 59 code cells on fresh Colab CPU. Outputs saved.
- [08_autoencoder](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/08_autoencoder.ipynb) · Passed all 30 code cells on fresh Colab CPU. Outputs saved.

### 16 · The Learner framework

[Official lecture and resources](https://course.fast.ai/Lessons/lesson16.html)

- [09_learner](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/09_learner.ipynb) · T4 training completed and outputs saved. The final nbdev export cell failed. Fresh retest pending.
- [10_activations](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/10_activations.ipynb) · T4 training completed and outputs saved. The final nbdev export cell failed. Fresh retest pending.

### 17 · Initialization and normalization

[Official lecture and resources](https://course.fast.ai/Lessons/lesson17.html)

- [11_initializing](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/11_initializing.ipynb) · Pending Colab verification.

### 18 · Accelerated SGD & ResNets

[Official lecture and resources](https://course.fast.ai/Lessons/lesson18.html)

- [12_accel_sgd](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/12_accel_sgd.ipynb) · Pending Colab verification.
- [13_resnet](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/13_resnet.ipynb) · Pending Colab verification.

### 19 · DDPM and Dropout

[Official lecture and resources](https://course.fast.ai/Lessons/lesson19.html)

- [14_augment](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/14_augment.ipynb) · Pending Colab verification.
- [15_DDPM](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/15_DDPM.ipynb) · Pending Colab verification.

### 20 · Mixed Precision

[Official lecture and resources](https://course.fast.ai/Lessons/lesson20.html)

- [09_learner](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/09_learner.ipynb) · T4 training completed and outputs saved. The final nbdev export cell failed. Fresh retest pending.
- [16A_StyleTransfer](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/16A_StyleTransfer.ipynb) · Pending Colab verification.
- [16B_NCA](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/16B_NCA.ipynb) · Pending Colab verification.
- [17_DDPM_v2](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/17_DDPM_v2.ipynb) · Pending Colab verification.
- [18_fid](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/18_fid.ipynb) · Pending Colab verification.

### 21 · DDIM

[Official lecture and resources](https://course.fast.ai/Lessons/lesson21.html)

- [19_DDPM_v3](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/19_DDPM_v3.ipynb) · Pending Colab verification.
- [20_DDIM](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/20_DDIM.ipynb) · Pending Colab verification.
- [21_cifar10_and_wandb](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/21_cifar10_and_wandb.ipynb) · Pending Colab verification.
- [22_cosine](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/22_cosine.ipynb) · Pending Colab verification.

### 22 · Karras et al. (2022)

[Official lecture and resources](https://course.fast.ai/Lessons/lesson22.html)

- [22_noise-pred](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/22_noise-pred.ipynb) · Pending Colab verification.
- [23_karras](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/23_karras.ipynb) · Pending Colab verification.
- [24_imgnet_tiny](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/24_imgnet_tiny.ipynb) · Pending Colab verification.

### 23 · Super-resolution

[Official lecture and resources](https://course.fast.ai/Lessons/lesson23.html)

- [24_imgnet_tiny](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/24_imgnet_tiny.ipynb) · Pending Colab verification.
- [25_superres](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/25_superres.ipynb) · Pending Colab verification.

### 24 · Attention & transformers

[Official lecture and resources](https://course.fast.ai/Lessons/lesson24.html)

- [26_diffusion_unet](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/26_diffusion_unet.ipynb) · Pending Colab verification.
- [27_attention](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/27_attention.ipynb) · Passed all 36 code cells on fresh Colab CPU, including the Diffusers equivalence check. Outputs saved.
- [28_diffusion-attn-cond](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/28_diffusion-attn-cond.ipynb) · Pending Colab verification.

### 25 · Latent diffusion

[Official lecture and resources](https://course.fast.ai/Lessons/lesson25.html)

- [29_vae](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/29_vae.ipynb) · Pending Colab verification.
- [30_lsun_diffusion-latents](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/30_lsun_diffusion-latents.ipynb) · Pending Colab verification.
- [30_lsun_diffusion-simple](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/30_lsun_diffusion-simple.ipynb) · Pending Colab verification.
- [31_imgnet_latents-widish](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/31_imgnet_latents-widish.ipynb) · Pending Colab verification.
- [Simple Diffusion for audio](https://colab.research.google.com/drive/1b3CeZB2FfRGr5NPYDVvk34hyZFBtgub5?usp=sharing) · External lecture notebook. Pending Colab verification.
- [Diffusion for audio](https://colab.research.google.com/github/huggingface/diffusion-models-class/blob/main/unit4/02_diffusion_for_audio.ipynb) · External reference. Pending Colab verification.

### Part 2 supplemental notebooks

- [24_imgnet_tiny-wide](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/24_imgnet_tiny-wide.ipynb) · Pending Colab verification.
- [24_imgnet_tiny-widish](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/24_imgnet_tiny-widish.ipynb) · Pending Colab verification.
- [24a_imgnet_tiny-200](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/24a_imgnet_tiny-200.ipynb) · Pending Colab verification.
- [_16_learnerdict](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/_16_learnerdict.ipynb) · Pending. This upstream fragment expects learner and dataset state defined elsewhere.
- [_DDPM_profiler](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/_DDPM_profiler.ipynb) · Pending. The upstream sampling output records a CUDA out-of-memory error.
- [_Diffusion_Model_Test](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/_Diffusion_Model_Test.ipynb) · Pending Colab verification.
- [_callbacks](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/_callbacks.ipynb) · Pending Colab verification.
- [_learner_cb_chain](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/_learner_cb_chain.ipynb) · Pending. The example uses historical callback APIs.
- [consistency](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/consistency.ipynb) · Pending Colab verification.
- [segmentation](https://colab.research.google.com/github/shekhawatxyz/fastai-2022/blob/master/part2/nbs/segmentation.ipynb) · Pending Colab verification.
