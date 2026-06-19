SELECT
    CAST(SeniorCitizen AS INTEGER) AS senior_citizen,
    Partner AS partner,
    Dependents AS dependents,
    CAST(tenure AS REAL) AS tenure,
    PhoneService AS phone_service,
    InternetService AS internet_service,
    OnlineSecurity AS online_security,
    TechSupport AS tech_support,
    Contract AS contract,
    PaperlessBilling AS paperless_billing,
    PaymentMethod AS payment_method,
    CAST(MonthlyCharges AS REAL) AS monthly_charges,
    CAST(NULLIF(TRIM(TotalCharges), '') AS REAL) AS total_charges,
    (
        CASE WHEN PhoneService = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN MultipleLines = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN InternetService != 'No' THEN 1 ELSE 0 END +
        CASE WHEN OnlineSecurity = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN OnlineBackup = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN DeviceProtection = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN TechSupport = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN StreamingTV = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN StreamingMovies = 'Yes' THEN 1 ELSE 0 END
    ) AS service_count,
    CASE
        WHEN CAST(NULLIF(TRIM(TotalCharges), '') AS REAL) > 0
        THEN CAST(MonthlyCharges AS REAL) / CAST(TotalCharges AS REAL)
        ELSE 0
    END AS monthly_to_total_ratio,
    CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END AS churn
FROM customers
WHERE NULLIF(TRIM(TotalCharges), '') IS NOT NULL;
