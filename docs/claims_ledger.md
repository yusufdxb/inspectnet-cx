# InspectNet-CX Public Claims Ledger

This ledger is scoped to the public README, model card, proof status, verification report, and
`hf_package/inspectnet-cx` package draft. Every verified claim below points to a local source
artifact. These are local-machine evidence claims on the x86 workstation with local MVTec AD `bottle` data, as part of a research and reproduction harness for MVTec AD.

## Verified Claims

| claim | source artifact |
| --- | --- |
| Real MVTec AD `bottle` data is configured locally with 209 normal train images, 20 normal test images, 63 anomalous test images, and 63 masks. | `reports/verification/dataset_provenance_mvtec_ad_bottle.json`; `reports/verification/anomalib_padim_mvtec_ad_bottle_result.json` |
| Preserved Anomalib PaDiM, ResNet-18, CPU fit/test completed on local MVTec AD `bottle` with image AUROC `0.9960`, image F1 `0.9756`, pixel AUROC `0.9794`, and pixel F1 `0.6808`. | `reports/verification/anomalib_padim_mvtec_ad_bottle_result.json` |
| Additional PaDiM rerun completed on the same local category with image AUROC `0.9984`, image F1 `0.9841`, pixel AUROC `0.9786`, and pixel F1 `0.6747`. | `reports/verification/padim_rerun_mvtec_ad_bottle_result.json` |
| CPU classical patch-difference sanity baseline completed with image AUROC `0.9151`, image F1 `0.7692`, pixel AUROC `0.8765`, and pixel F1 `0.4750`. | `reports/verification/classical_patchdiff_rerun_mvtec_ad_bottle_result.json` |
| Reusable Anomalib PaDiM checkpoint inference predicts `normal` for MVTec AD `bottle/test/good/000.png`. | `reports/verification/prediction_padim_good_000.json` |
| Reusable Anomalib PaDiM checkpoint inference predicts `anomaly` for MVTec AD `bottle/test/broken_large/000.png`. | `reports/verification/prediction_padim_broken_large_000.json` |
| Prediction JSONs include expected labels, predicted labels, backend metadata, and checkpoint provenance for the PaDiM backend. | `reports/verification/prediction_padim_good_000.json`; `reports/verification/prediction_padim_broken_large_000.json` |
| Phase 0 ONNX export exists and ONNX Runtime verification passed for the placeholder model. | `reports/verification/onnx_export_phase0.json` |
| Phase 0 OpenVINO conversion exists, while binary mask parity remains unstable around threshold boundaries. | `reports/verification/openvino_export_phase0.json`; `reports/verification/openvino_parity_phase0.json`; `reports/verification/openvino_parity_investigation.json` |
| Trained Anomalib PaDiM ONNX and OpenVINO export artifacts were created. | `reports/verification/anomalib_padim_export_status.json` |
| Trained exported PaDiM ONNX/OpenVINO artifacts load, but parity fails over the 83-image local bottle test folder. | `reports/verification/anomalib_padim_export_smoke.json` |
| The HF package draft includes report copies, example prediction JSONs, dependency pins, an artifact index, and a dataset not-bundled note. | `hf_package/inspectnet-cx/artifact_index.json`; `hf_package/inspectnet-cx/README.md` |
| Workstation latency measured on the dev workstation (AMD Ryzen 9 9900X + NVIDIA Blackwell consumer GPU): CUDA 256 px median 0.275 ms/img (p95 0.391 ms), CUDA 512 px median 0.474 ms/img (p95 0.622 ms), CPU 256 px median 0.685 ms/img (p95 0.894 ms), CPU 512 px median 2.956 ms/img (p95 3.217 ms). | `reports/latency_workstation.json` (gitignored; captured 2026-05-17) |

## Partially Verified Claims

| claim | current boundary |
| --- | --- |
| ONNX/OpenVINO export path exists. | Verified as artifact creation and integration-check loading, but trained export parity is not clean and checkpoint-to-export parity is an open item. |
| OpenVINO Phase 0 parity is close. | Continuous outputs are close in `reports/verification/openvino_parity_investigation.json`, but binary masks are unstable at hard-threshold boundaries. |
| The prediction CLI can be run by another user. | Commands are documented and local examples work; another user must provide their own MVTec AD copy and local checkpoint artifacts because dataset files are not bundled. |

## Open Items

| open item | evidence or note |
| --- | --- |
| Production or factory deployment readiness. | Open; requires trained checkpoint parity, target-hardware latency, monitoring, calibration, and operator workflow evidence. |
| Jetson Orin NX edge validation. | Open; measurements were taken on the x86 workstation, and Jetson Orin NX 16GB validation is a future goal. |
| TensorRT compatibility. | Open; export artifacts exist for ONNX and OpenVINO, with trained-export parity recorded as `loaded_parity_failed`. |
| Cross-category or cross-dataset benchmark quality. | Open; the results in this ledger cover local MVTec AD `bottle`. |
| Clean trained PaDiM ONNX/OpenVINO parity. | `reports/verification/anomalib_padim_export_smoke.json` is `loaded_parity_failed`. |
| Trained native InspectNet-CX detector checkpoint. | Open; the metrics in this ledger come from the Anomalib PaDiM baseline. |

## Claims To Remove Or Soften

| wording risk | required wording |
| --- | --- |
| Any standalone "benchmark performance" claim without `bottle`, local path, method, and report path. | Say "local MVTec AD `bottle` PaDiM baseline evidence" and cite the report. |
| Any "export-ready", "deployment-ready", "OpenVINO-ready", "edge-ready", or "Jetson-ready" phrasing. | Say "export artifacts exist and load, but trained export parity is not clean enough for deployment claims. Workstation latency is measured on the dev workstation (AMD Ryzen 9 9900X + NVIDIA Blackwell consumer GPU): CUDA median 0.474 ms/img at 512 px." |
| Any implication that the Phase 0 placeholder model is the trained anomaly detector behind the PaDiM metrics. | Say the metrics belong to an Anomalib PaDiM baseline artifact, not a trained native InspectNet-CX checkpoint. |
| Any implication that MVTec AD images are included in the HF package. | Say MVTec AD is CC BY-NC-SA 4.0 and is not bundled. |
