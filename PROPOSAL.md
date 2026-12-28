# Final Year Project Proposal

## Title

**Flow-Based Network Intrusion Detection Using Machine Learning: A
Transparent Logistic-Regression Baseline with Evaluation on Synthetic and
Public Benchmark Data**

## Abstract

Network intrusion detection systems (NIDS) help administrators identify
malicious activity such as port scanning, distributed denial-of-service
(DDoS) flooding, and brute-force login attempts. Signature-based systems
detect known attacks reliably but struggle with variations, while
machine-learning approaches can learn statistical patterns of traffic
behaviour. This project builds a complete, explainable flow-based
intrusion-detection pipeline in Python: labelled traffic flows are
represented by statistical features (packet/byte rates, TCP flag ratios,
unique destination ports and addresses, failed-login counts), and a
multiclass logistic-regression classifier — implemented from scratch with
numpy so that every computation can be inspected — is trained to
distinguish normal traffic from port-scan, DDoS-like, and brute-force
flows. Development begins on a clearly labelled synthetic dataset
generated from documented statistical distributions, which allows the
pipeline, feature engineering, and evaluation methodology to be validated
offline; the same pipeline is then applied to a public benchmark dataset
(CICIDS2017 or NSL-KDD) for a credible assessment. Evaluation emphasises
per-class precision, recall, and F1-score, confusion matrices, and recall
at a fixed false-positive rate, rather than accuracy alone. The expected
outcome is a working, well-documented defensive tool and an honest
analysis of where simple models succeed, where they fail, and what would
be required for production use. No attack traffic is generated against
any real system at any stage.

## Objectives

1. To design a flow-level feature set that captures the statistical
   behaviour of normal, port-scan, DDoS-like, and brute-force traffic
   without inspecting packet payloads.
2. To implement multiclass logistic regression (one-vs-rest) from scratch
   using numpy, including standardisation, gradient descent, and L2
   regularisation, so the model is fully transparent.
3. To build a reproducible evaluation harness reporting per-class
   precision, recall, F1-score, macro averages, and confusion matrices on
   held-out data, with seed-sensitivity checks.
4. To validate the pipeline on synthetic data, then retrain and evaluate
   on a public benchmark (CICIDS2017 or NSL-KDD) with leakage-safe
   preprocessing and imbalance-aware evaluation.
5. To analyse errors (which classes are confused, and why) and document
   the limits of the approach honestly, including false-positive
   implications at realistic traffic volumes.

## Scope

**In scope:**
- Offline, flow-based (metadata-only) classification of four classes:
  normal, port scan, DDoS-like flood, brute force.
- Synthetic data generation with documented distributions for development
  and teaching, clearly labelled as synthetic in all outputs.
- Benchmark evaluation on CICIDS2017 or NSL-KDD using the same feature
  philosophy and evaluation harness.
- A command-line tool producing text, Markdown, HTML, and JSON reports.

**Out of scope:**
- Live packet capture, inline blocking, or deployment on a production
  network.
- Payload/deep-packet inspection and decryption of encrypted traffic.
- Generating or launching real attacks against any system; all attack
  patterns are statistical imitations or pre-recorded benchmark data.
- Claiming production readiness; the deliverable is a research/teaching
  prototype with documented limitations.

## Methodology

1. **Literature and dataset study.** Review flow-based IDS research and
   the documentation and known caveats of CICIDS2017 and NSL-KDD
   (labelling issues, leakage-prone identifier columns, class imbalance).
2. **Synthetic data generation.** Define per-class statistical
   distributions over flow fields (duration, packet/byte counts, SYN/ACK/
   RST counts, unique destination ports/IPs, failed logins,
   inter-arrival time), with deliberate overlap and noise so classes are
   not trivially separable. Fix and record random seeds for
   reproducibility.
3. **Feature engineering.** Derive 14 numeric features: log-transformed
   counts and rates, flag ratios, and a well-known-port indicator.
   Standardise using training-split statistics only to prevent leakage.
4. **Model implementation.** Implement one-vs-rest logistic regression
   with full-batch gradient descent and L2 regularisation in numpy;
   verify learning behaviour via training-loss curves and unit tests.
5. **Evaluation.** Stratified train/test split; per-class precision,
   recall, F1; confusion matrix; macro averages; repeated runs across
   seeds to measure sensitivity. On benchmark data, additionally report
   per-attack recall at fixed false-positive rates and use
   time/host-aware splitting where the data permits.
6. **Error analysis and comparison.** Inspect misclassifications,
   compare against at least one alternative (e.g. a decision tree or
   random forest, if scikit-learn is available) under identical splits,
   and discuss trade-offs in interpretability versus performance.
7. **Documentation and reporting.** Produce a user README, generated
   reports, and a final project report stating methods, results, and
   limitations without overstating synthetic-data findings.

## Timeline (16 weeks)

| Weeks | Activity | Milestone |
|---|---|---|
| 1–2 | Literature review; dataset study (CICIDS2017, NSL-KDD); requirements | Proposal finalised; dataset choice justified |
| 3–4 | Synthetic flow generator with documented distributions; feature extraction | Labelled synthetic dataset generated and sanity-checked |
| 5–6 | Logistic regression from scratch; standardisation; unit tests | Model trains and loss decreases reliably |
| 7–8 | Evaluation harness: metrics, confusion matrix, seed sensitivity; first full synthetic results | Report generated; error analysis v1 |
| 9–10 | Benchmark data preparation: cleaning, leakage-column removal, feature mapping | Benchmark dataset ready with documented preprocessing |
| 11–12 | Benchmark training/evaluation; imbalance handling; recall at fixed FPR | Benchmark results table |
| 13 | Comparison model (e.g. random forest) under identical splits | Comparison analysis |
| 14 | Robustness checks: seed variation, feature ablation, threshold analysis | Ablation/sensitivity results |
| 15 | Documentation: README, user guide, final report drafting | Draft report complete |
| 16 | Final testing, presentation preparation, submission | Submitted project and viva-ready demo |

## Expected Outcomes

- A working, offline intrusion-detection prototype that classifies flows
  into normal, port-scan, DDoS-like, and brute-force categories and
  produces interpretable reports (text/Markdown/HTML/JSON).
- A validated evaluation methodology: held-out testing, per-class
  metrics, confusion matrices, and seed-sensitivity analysis. On the
  synthetic development data the current implementation achieves about
  0.98 accuracy/macro-F1 across seeds (0.980–0.988); this figure is
  expected to drop, possibly substantially, on real benchmark data, and
  reporting that drop honestly is itself a project outcome.
- An evidence-based discussion of failure modes (e.g. slow brute force
  resembling normal logins, false-positive volume at realistic base
  rates) and of what additional work — live capture, drift handling,
  threshold tuning with analysts, adversarial testing — production use
  would require.
- Reusable, documented code and tests suitable for teaching and for
  extension to further attack classes or models in future work.
