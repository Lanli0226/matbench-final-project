from pathlib import Path
import json, subprocess, sys
repo = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'final_project/matbench_expt_is_metal').is_dir())
task = repo/'final_project/matbench_expt_is_metal'
result = subprocess.run([sys.executable, str(task/'src/classifier_comparison/verify.py'), '--output', str(task/'runs/classifier_comparison/colab-t4-20261126'), '--check-inventory'], check=True, capture_output=True, text=True)
print(result.stdout.strip())
summary = json.loads((task/'runs/classifier_comparison/colab-t4-20261126/verified_summary.json').read_text())
for row in summary:
    print(row['model'], 'BA', format(row['ba_mean'], '.6f'), '+/-', format(row['ba_seed_sd'], '.6f'), 'AUC', format(row['auc_mean'], '.6f'))
