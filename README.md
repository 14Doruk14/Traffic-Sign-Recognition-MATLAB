# Project 4 - Data Analysis and Pattern Recognition System (MATLAB)

Traffic-sign recognition on the GTSRB training set (43 classes, 39 209 images).
All recognition methods (KNN, Mahalanobis, naive Bayes, SVM, CNN with back-propagation)
are written by hand; no toolbox classifiers are used.

## Run

1. Put the GTSRB training images in `GTSRB/Final_Training/Images/<class>/` (one folder per class).
2. In MATLAB, go to this folder and run:

| Command | What it does | Time |
|---|---|---|
| `main` | Tasks 1-8 + Task 6: analysis, features, all methods, plots. Saves `results/pipeline.mat`, `results/recognition.mat` | ~15-25 min |
| `app` | Task 9: user interface (load results, choose method/parameters, train, compare, CNN drawing) | - |
| `finalReport` | Task 10: checks, unit + integration tests, figures, `docs/REPORT.md` | ~2 min |
| `showResults` | Test results class by class for the best (or chosen) method | ~1 min |
| `runtests('tests')` | Tests only | ~10 s |

## Folders

```
main.m  app.m  finalReport.m  showResults.m
src/interfaces/         projectConfig (settings + interface contract), methodRegistry
src/data_analysis/      Tasks 1-5, 7, 8: loadImages, splitData, entropyAnalysis, dynamicRange,
                        extractFeatures, rankFeatures, selectFeatures, separability, runPipeline
src/pattern_recognition/ Task 6: knn*, mahal*, nb*, svm*, cnn* (conv/pool/backprop), runMethod, runRecognition
src/ui/                 Task 9: launchApp + plotting functions
tests/                  Task 10: testProject (17 tests)
results/                saved results and figures
docs/                   REPORT.md (generated)
```

## Tasks

| Task | Where | Rule / method |
|---|---|---|
| 1 Resolution | `entropyAnalysis` | first R whose next doubling adds < 0.3 bits of mean entropy |
| 2 Dynamic range | `dynamicRange` | finest level count with >= 50 % of bins occupied per image |
| 3 Features | `extractFeatures` | mean of each region of a GxG grid (4x4 = 16-D) |
| 4 Ranking | `rankFeatures` | single-feature 1NN validation accuracy (+ mutual information) |
| 5 Selection | `selectFeatures` | smallest top-k within 0.01 of all-feature accuracy (+ forward selection) |
| 6 Recognition | `runRecognition` | KNN, Mahalanobis, naive Bayes, SVM, CNN on the same split, accuracy + time |
| 7 Separability | `separability` | share of distinct (quantized) vectors that belong to one class |
| 8 Grid | `runPipeline` | smallest of 4x4 / 5x5 / 6x6 reaching 0.88 validation accuracy |
| 9 Interface | `launchApp` | uifigure app |
| 10 Testing / report | `tests/`, `finalReport` | unit + end-to-end tests, report |

The data are split once (stratified, seed 1) into 60 % train / 20 % validation / 20 % test.
Every choice uses train/validation; the test set is only used for the final numbers.
All thresholds are in `src/interfaces/projectConfig.m`.

## Results (full GTSRB training set, test split)

| Method | Test accuracy |
|---|---|
| KNN (k tuned, 28 selected features of a 6x6 grid) | 86.6 % (89x faster than the naive version) |
| Mahalanobis | 64.1 % |
| Naive Bayes | 41.6 % |
| SVM (random Fourier features, Pegasos) | 50.7 % |
| CNN (32x32 images, hand-written backprop) | 98.0 % |

Figures are in `results/figures/`, the generated report in `docs/REPORT.md`.
The dataset (`GTSRB/`) and the `.mat` result files are not in the repository: download GTSRB and run `main`.
