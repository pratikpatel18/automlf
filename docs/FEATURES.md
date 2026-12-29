# Features — AutoML Forge

Priority: **P0** = must have for the demo/viva · **P1** = should have for v1.0 · **P2** = stretch.
Each feature has acceptance criteria (AC) and the phase that delivers it ([TODO.md](TODO.md)). Option details are in [MENU_CARD.md](MENU_CARD.md).

---

## A. Account & access
| ID | Feature | Pri | Phase | Acceptance criteria |
|---|---|---|---|---|
| A1 | Register / login / logout | P0 | 3 | JWT issued; wrong password → 401; 5 failures lock 15 min |
| A2 | Refresh-token rotation | P1 | 3 | Reused refresh token → 401 |
| A3 | Per-user isolation | P0 | 3, 22 | IDOR suite: user B gets 404 on all of user A's resources |
| A4 | Admin page (users, jobs, stats) | P2 | 22 | Non-admin → 403; admin page hidden for users |

## B. Data upload
| ID | Feature | Pri | Phase | AC |
|---|---|---|---|---|
| B1 | Upload CSV / XLSX / Parquet | P0 | 4 | 3 formats accepted; other types → 415 |
| B2 | Encoding & delimiter detection | P1 | 4 | `;`-separated Latin-1 file parses correctly |
| B3 | Size / shape limits | P0 | 4 | 201 MB → 413; 501 columns → 422 |
| B4 | Preview & schema | P0 | 4 | First 100 rows in < 2 s for a 100k-row file |
| B5 | Light profile at upload | P0 | 4 | `profile_summary` stored; used by the Menu Card |
| B6 | Duplicate-upload warning | P2 | 4 | Same SHA-256 → `duplicate_of` set |

## C. Menu Card (user options)
| ID | Feature | Pri | Phase | AC |
|---|---|---|---|---|
| C1 | Target selection + task auto-detection | P0 | 6, 10 | Titanic `Survived` → binary; Ames `SalePrice` → regression; Wine `quality` → multiclass |
| C2 | Presets quick / balanced / thorough | P0 | 10 | Each preset produces a valid config for all 3 task types |
| C3 | Cleaning options (toggles, thresholds, tokens, datetime parts, leakage action) | P0 | 7, 10 | Every toggle off → the corresponding action is absent from the audit log |
| C4 | Preprocessing options (imputation, indicators, outliers, skew, scaling, encoding, feature selection, PCA, imbalance, target transform) | P0 | 8, 10 | Every choice builds and fits (combinatorial property test) |
| C5 | Column overrides (type, imputation, encoding, outliers) | P0 | 8, 10 | Override wins over global and auto; audited with `decided_by=user` |
| C6 | Algorithm checklist filtered by task, with speed/interpretability badges | P0 | 9, 10 | Regression hides logistic_regression / naive_bayes |
| C7 | Tuning mode, budget, max trials | P0 | 10, 12 | `defaults_only` → exactly 1 trial per algorithm |
| C8 | Metric dropdown with task defaults | P0 | 9, 10 | Binary default ROC AUC; regression default RMSE |
| C9 | Explainability & output options | P1 | 10, 15, 17 | `include_cleaned_data=false` → no `data/` folder, notebook or EDA report in the ZIP |
| C10 | Plan preview (dry run) | P0 | 10 | Shows per-column steps + reasons + pipelines; no compute job started |
| C11 | Validation V-01…V-16 with rule IDs | P0 | 10 | One test per rule |
| C12 | Saved personal presets | P1 | 10 | Save → reuse → same config |
| C13 | Backend-driven menu (no hard-coded options in UI) | P0 | 10, 20 | Adding a processing option shows it in the UI without UI changes |

## D. Automated profiling & EDA
| ID | Feature | Pri | Phase | AC |
|---|---|---|---|---|
| D1 | Type inference (7 types) | P0 | 5 | One unit test per rule passes |
| D2 | Univariate EDA: statistics, histograms, box plots, top categories | P0 | 5 | Shown in the EDA tab |
| D3 | Correlations (Pearson / Spearman / Cramér's V) | P1 | 5 | Heatmap of the top 30 columns |
| D4 | Target analysis & imbalance ratio | P0 | 6 | Ratio shown; warning when < 0.2 |
| D5 | Data-quality warnings | P0 | 6 | High missing, constant, ID-like, text, leakage hints listed |
| D6 | HTML EDA report | P1 | 6 | Included in the ZIP if `include_eda_report` |
| D7 | Feature-vs-target analysis + statistical tests | P0 | 6 | Box/target-rate/scatter plots + p-values for Telco and House Prices |
| D8 | Missing-value patterns | P1 | 5 | Bar + missingness matrix + co-missing correlation |
| D9 | Association ranking (mutual information) | P0 | 6 | Top-20 chart; `eda.max_columns` columns plotted in detail |
| D10 | Rule-based key insights | P1 | 6 | Each insight rule triggered by a synthetic fixture |
| D11 | Dataset Explore view (before any job) | P1 | 20 | Light-profile EDA right after upload |
| D12 | EDA options in the Menu Card | P1 | 10 | `eda.bivariate=false` → no bivariate section |

## E. Automated cleaning
| ID | Feature | Pri | Phase | AC |
|---|---|---|---|---|
| E1 | Missing tokens, missing-target rows, duplicates | P0 | 7 | Synthetic messy data cleaned as expected |
| E2 | Numeric-as-text coercion | P0 | 7 | Telco `TotalCharges` becomes numeric |
| E3 | Drop constant / ID-like / high-missing / text columns | P0 | 7 | Each drop has an audit entry |
| E4 | Datetime parts | P1 | 7 | Date column → selected parts |
| E5 | Leakage-suspect detection on train | P1 | 8 | Injected copy-of-target column is dropped (or warned) |
| E6 | Audit log with `decided_by` | P0 | 7 | 100% of changes listed with reason |

## F. Preprocessing (leakage-safe)
| ID | Feature | Pri | Phase | AC |
|---|---|---|---|---|
| F1 | Auto rules per MENU_CARD.md §6 | P0 | 8 | Rule tests per step |
| F2 | Custom transformers (IQR winsorizer, z-score capper, datetime features) | P1 | 7–8 | Unit-tested fit/transform |
| F3 | Unseen categories at inference | P0 | 8 | No exception |
| F4 | Model-dependent auto (scaling, capping, class weight vs SMOTE) | P1 | 8 | Trees get unscaled, uncapped data under `auto` |
| F5 | **Leakage-safe pipelines** | P0 | 8 | Leakage suite green |
| F6 | Shared plan resolver (preview = real run logic) | P0 | 8, 10 | Same function used by API and agent (test) |

## G. Training & tuning
| ID | Feature | Pri | Phase | AC |
|---|---|---|---|---|
| G1 | 14 built-in algorithms via plugin registry | P0 | 9 | All pass the plugin contract test |
| G2 | Add an algorithm with one file | P0 | 9 | Viva demo: CatBoost appears after restart |
| G3 | Cross-validation | P0 | 11 | CV mean ± std reported |
| G4 | Optuna within budget | P0 | 12 | Job finishes within budget × 1.2 |
| G5 | MLflow tracking (nested runs) | P0 | 13 | Every trial visible in the MLflow UI |
| G6 | Parallel training | P1 | 18 | 2 trainers run concurrently (Prefect logs) |
| G7 | Fault isolation | P0 | 11, 18 | Failing plugin → job `partial_success` |
| G8 | Cancel a running job | P1 | 18 | `cancelled` within 30 s |
| G9 | Large-data sampling for svm/knn | P1 | 11 | `sampled_rows` = 20,000; W-03 shown |

## H. Comparison & evaluation
| ID | Feature | Pri | Phase | AC |
|---|---|---|---|---|
| H1 | Direction-aware leaderboard | P0 | 14 | RMSE ranks lower = better |
| H2 | Dummy baseline | P0 | 14 | Baseline row shown |
| H3 | Classification plots | P0 | 14 | Confusion, ROC, PR, calibration rendered |
| H4 | Regression plots | P0 | 14 | Predicted vs actual, residuals rendered |
| H5 | Latency & size | P1 | 14 | Leaderboard columns present |
| H6 | Overfit / weak-signal warnings | P1 | 14 | Triggered by synthetic cases |
| H7 | MLflow registry alias `champion` | P1 | 14 | `models:/job-<id>-best@champion` loads |

## I. Explainability
| ID | Feature | Pri | Phase | AC |
|---|---|---|---|---|
| I1 | SHAP global (bar + beeswarm) | P0 | 15 | For the models in `scope` |
| I2 | Dependence plots, top 3 | P1 | 15 | |
| I3 | Local explanations (0–20) | P1 | 15 | Count equals `local_samples` |
| I4 | Permutation-importance fallback | P0 | 15 | Forced timeout uses the fallback + audit entry |

## J. Dashboard
| ID | Feature | Pri | Phase | AC |
|---|---|---|---|---|
| J1 | Datasets page | P0 | 20 | Upload, preview, delete |
| J2 | **Menu Card wizard** (9 steps, MENU_CARD.md §1) | P0 | 20 | Rendered from `/options/menu`; plan preview before Run |
| J3 | Live progress | P0 | 21 | Stage tracker refreshes every 2 s; Cancel works |
| J4 | Results tabs (8, PROJECT_SPECS FR-10.2) | P0 | 21 | All render for a succeeded job |
| J5 | Jobs history + rerun | P1 | 21 | Rerun creates an identical config |

## K. Reporting & export
| ID | Feature | Pri | Phase | AC |
|---|---|---|---|---|
| K1 | HTML + PDF report incl. Menu Card choices | P0 | 16 | PDF opens; all sections present |
| K2 | Model card | P1 | 16 | Generated per job |
| K3 | **One-click ZIP** | P0 | 17, 19 | Layout matches ARCHITECTURE.md §7 per `output.*` |
| K4 | Inference kit | P0 | 17 | `predict.py` works in a fresh venv |
| K5 | Reproducible `config.yaml` | P1 | 17 | `flows --config config.yaml` repeats the job with the same scores (O7) |
| K6 | ZIP checksum | P2 | 17 | SHA-256 shown in the UI |

## L. Deployment & monitoring (project brief item 14, optional)
| ID | Feature | Pri | Phase | AC |
|---|---|---|---|---|
| L1 | One-click deploy → endpoint + API key | P2 | 23 | `curl` predict works |
| L2 | Input schema validation | P2 | 23 | Wrong type → 422 |
| L3 | Prediction logging | P2 | 23 | Rows in `prediction_logs` |
| L4 | Evidently drift report | P2 | 23 | Shifted data flags drift |

## M. Intelligence (bonus)
| ID | Feature | Pri | Phase | AC |
|---|---|---|---|---|
| M1 | Insight Agent summary (aggregates only) | P2 | B1 | Number-consistency guard passes; off by default |

## N. Platform quality
| ID | Feature | Pri | Phase | AC |
|---|---|---|---|---|
| N1 | One-command Docker Compose stack | P0 | 1 | `docker compose up` on a fresh Windows machine |
| N2 | `/health` and `/ready` | P0 | 1–2 | `/ready` → 503 when MinIO is down |
| N3 | Structured logs with request/job IDs | P1 | 2 | |
| N4 | CI: lint, types, tests, security | P0 | 0, 22, 24 | Green on `main` |
| N5 | Demo datasets + benchmarks | P1 | 4, 24 | `BENCHMARKS.md` with 5 datasets |

---

## Release scope
- **MVP — end of Phase 21 (`v0.9.0-mvp`):** all P0 features in A–K and N.
- **v1.0.0 — end of Phase 24:** all P0 + P1, and L (deployment & drift).
- **v1.1.0 — bonus B1:** M1.
