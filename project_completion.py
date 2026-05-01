import os

checks = [
    ("RUBRIC-1: FLOW DIAGRAM",                 ["reports/flow_diagram.py", "reports/flow_diagram.png"]),
    ("RUBRIC-2: COMPLETE EDA NOTEBOOK",        ["notebooks/01_EDA_and_Preprocessing.ipynb", "reports/eda_figures/class_balance.png", "reports/eda_figures/sample_grid.png"]),
    ("RUBRIC-3: MODEL ARCHITECTURE",           ["src/model.py", "notebooks/02_Model_Training.ipynb", "models/best_model.h5", "models/resnet50_model.h5", "reports/model_architecture.png"]),
    ("RUBRIC-4: EVALUATION NOTEBOOK",          ["notebooks/03_Evaluation.ipynb", "reports/confusion_matrix.png", "reports/roc_curve.png"]),
    ("RUBRIC-5: GRAD-CAM IMPLEMENTATION",      ["src/gradcam.py", "notebooks/04_XAI.ipynb", "reports/gradcam_results.png"]),
    ("RUBRIC-6: DEPLOYMENT READINESS",         ["app/gradio_app.py", "reports/deployment_plan.md"]),
    ("NOVELTY-1: MC DROPOUT UNCERTAINTY",      ["notebooks/05_Uncertainty_Analysis.ipynb", "results/uncertainty_results.csv", "results/triage_thresholds.json", "reports/uncertainty_distribution.png"]),
    ("NOVELTY-2: SHAP ANALYSIS",               ["reports/shap_vs_gradcam_comparison.png"]),
    ("NOVELTY-3: MODEL OPTIMIZATION",          ["src/optimize_model.py", "models/model_quantized.tflite"]),
    ("NOVELTY-4: API INTEGRATION",             ["app/api.py", "app/test_api.py"]),
    ("NOVELTY-5: INTERACTIVE DASHBOARD",       ["app/dashboard.py", "reports/dashboard_preview.png"])
]

def verify():
    print("===========================================================================")
    print("PROJECT COMPLETION CHECKLIST")
    print("===========================================================================")
    all_passed = True
    for name, files in checks:
        missing = [f for f in files if not os.path.exists(f)]
        if len(missing) == 0:
            print(f"[OK] {name}")
        else:
            print(f"[MISSING] {name} (Missing: {', '.join(missing)})")
            all_passed = False
    
    print("===========================================================================")
    if all_passed:
        print("ALL DELIVERABLES COMPLETED SUCCESSFULLY!")
    else:
        print("SOME DELIVERABLES ARE MISSING.")

if __name__ == "__main__":
    verify()
