# Dataset preparation

These scripts consume the Oxford v0.3.0 split table and prepared MSAs. Use the release's protein-antigen train and test cohort tables under `protein_train_preflight/` and `protein_test_preflight/`.

| Script | What it does |
| --- | --- |
| [verify_and_install.py](verify_and_install.py) | Verifies that paired and unpaired A3Ms match their query sequences and installs the manifests. |
| [audit_reference_chains.py](audit_reference_chains.py) | Checks auth and label chain IDs in the reference CIFs. |
| [normalize_references.py](normalize_references.py) | Gives ambiguous reference chains unique label IDs and verifies all atom coordinates are preserved. |
| [build_fold_jobs.py](build_fold_jobs.py) | Builds MSA-backed Protenix jobs and records each reference's chain roles and shared model input. |

After installing the verified MSAs, run the chain audit, reference normalization, and fold-job builder in that order, passing the same release path to each. They write to `fold_preflight/scoring_references/` and `fold_preflight/msa_only_jobs/`.
