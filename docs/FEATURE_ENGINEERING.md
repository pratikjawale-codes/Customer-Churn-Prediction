# Feature Engineering Specification

Implemented in `src/data_processing.py` (`ChurnDataPreprocessor`).

## Numeric & Derived Features (8)
1. `tenure` — Months with provider (validated `>= 0`)
2. `MonthlyCharges` — Current monthly bill USD (validated `>= 0`)
3. `TotalCharges` — Cumulative charges USD (coerced, imputed as `MonthlyCharges * tenure` if missing)
4. `charge_per_month_ratio` — `TotalCharges / max(MonthlyCharges * tenure, 1)`
5. `avg_monthly_spend` — `TotalCharges / max(tenure, 1)`
6. `total_services_count` — Count of active add-ons (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`)
7. `has_long_term_contract` — `1` for `One year` / `Two year`, else `0`
8. `is_auto_pay` — `1` if `PaymentMethod` contains `automatic`, else `0`

## Categorical Features (17)
- `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `tenure_group`
