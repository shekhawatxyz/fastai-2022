# Lesson 3 — Neural net foundations

- [My main notebook](lesson03-nn.ipynb): the original Colab rough notebook, cleaned up, with manual quadratic fitting, MSE and the lecture's gradient descent example. The 2022 video uses the second noisy draw after seed 42; the current upstream notebook uses MAE and different initial parameters. Continue the lecture here.
- [Tested Titanic reference](lesson03-titanic.ipynb): separate worked example of the spreadsheet mathematics. Do the spreadsheet yourself first if you want to avoid spoilers.

- [Titanic Google Sheet](https://docs.google.com/spreadsheets/d/16-i2BBQXSs5vFa8hp1-AzV1Q3JjF0LtMpluV9bn6aN4/edit): verified native spreadsheet from the lecture. Make a copy to work from scratch.

## Run locally

The code needs no GPU, fastai or fastbook installation for these exercises. In your existing environment, install the missing packages only. For a fresh CPU environment (Python 3.12 tested), for example:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/lesson03-requirements.txt
python -m ipykernel install --user --name fastai-lesson03 --display-name "fast.ai Lesson 3"
```

Select the kernel in JupyterLab, open the notebooks, and use Restart Kernel and Run All. In the Titanic notebook, either supply the original course workbook (`titanic.xlsx`) or Kaggle's `train.csv`, plus `test.csv` if you want a submission. Put the files alongside the notebook or set the corresponding paths in the first cell. Data files and generated submission are deliberately not committed.

For the spreadsheet portion of the lesson, use the [course workbook](https://github.com/fastai/course22) if you have it, or rebuild the calculation using the [Kaggle dataset](https://www.kaggle.com/competitions/titanic/data). The original workbook's linear model minimises `AA7` over `R4:AA4` on the linear tab. The matrix version minimises `AA1` over `S4:T13` on the mmult tab. Use a nonlinear Solver and allow negative weights. Google Sheets may need its Excel structured references translated to standard A1 references after conversion; the Google Sheets add-on itself was not tested.

## Verification (14 December 2026)

All code cells in both notebooks were executed in a local IPython session, using actual PyTorch CPU; both quadratic widget functions were also called at non-default parameter values. The hosted environment could not start a separate Jupyter kernel due to socket restrictions, so this tests the cell code and widget callbacks, not browser-side slider rendering. No GitHub Actions were used.

Python 3.12.16; PyTorch 2.9.1+cpu; NumPy 2.3.5; matplotlib 3.10.8; ipywidgets 8.1.9; pandas 2.2.3; openpyxl 3.1.5; SciPy 1.17.0; scikit-learn 1.8.0.

### Original workbook: 712 complete cases

All cached feature values, linear predictions, two hidden linear outputs, MMULT predictions, both ReLU outputs and the applicable squared losses matched independently calculated results within numerical tolerance.

| Model | Cached Excel MSE | SciPy Solver MSE (seed 42) |
|---|---:|---:|
| Linear | 0.14422715 | 0.144227 |
| Sum of two ReLUs | 0.14315210 | 0.143915 |

The optimizer converged for both; the neural objective is nonconvex, so the finite solution from a different initialisation is not expected to match the saved Excel weights or loss exactly.

### Full dataset: 891 labelled rows

The original workbook contains 177 missing ages and 2 missing embarkation values. The full-data exercise uses a stratified 712/179 split and fits preprocessing on training rows only.

| Model (3,000 full-batch gradient descent updates) | Training MSE | Validation MSE | Validation accuracy |
|---|---:|---:|---:|
| Linear | 0.139287 | 0.151630 | 81.56% |
| Sum of two ReLUs | 0.130539 | 0.142802 | 80.45% |

Majority-class validation accuracy: 61.45%. The lower-MSE two-ReLU model was refit on all 891 rows (MSE 0.132458) and generated all 418 predictions for Kaggle-format test data. There is no test accuracy without the hidden labels.

Both the workbook-input and CSV-input workflows were tested. The CSVs used for validation came from [Hands-On ML's Titanic dataset mirror](https://github.com/ageron/handson-ml2/tree/master/datasets/titanic). The workbook and CSV differ in five infant-age values due to roundoff (maximum difference 0.0033 years); both produced identical 418-row submissions in the tested run. The original workbook is not modified, and no Kaggle submission was made.

### Native Google Sheets verification

Converted the course workbook into a native Google Sheet, preserving its 4 tabs and three data tables. Replaced the converted MAX structured references with direct cell ranges (E4:E715 and F4:F715) and made the nnet first linear output and mmult loss refer to their own tab, not another tab's copy of the data.

Tested the live model by zeroing the linear and mmult weights: both objectives recalculated to 0.40449438, as expected from the survival labels. Restored the original weights and the live Google Sheets objectives returned to 0.1442271493 (linear) and 0.1431520964 (two ReLUs). Compared all 712 rows of linear, nnet and mmult outputs and all 891 source records against the original workbook; all values agreed within floating-point tolerance 1e-9. Use the linear AA7 or mmult AA1 objective and the weight ranges listed above. The original Drive workbook was not modified. No third-party Google Sheets Solver add-on was installed or tested; the local SciPy optimisation and live Sheets recalculation were verified separately. The browser visual check timed out; cell formulas, values and formatting metadata were checked through the Sheets API.

### Lecture-number comparison (15 December 2026)

Independently calculated the two noisy draws and the MSE gradients using NumPy: the first draw gives MSE 5.8336; the second gives 11.4648, gradient approximately [-10.9887, -2.1225, -4.0015], and first updated loss 10.1144. The accumulating-gradient loop prints 10.11, 7.88, 5.53, 3.86, 3.42 before its five updates, matching the 2022 lecture example. The notebook includes assertions for these values and a separate loop that clears gradients. PyTorch was unavailable in this verification environment, so the new PyTorch cells were not executed here.
