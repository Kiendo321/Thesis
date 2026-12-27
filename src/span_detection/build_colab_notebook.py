"""Generate & validate notebooks/CrossSpan_mmBERT_Colab_Full.ipynb for Google Colab Pro (L4/A100)."""

from pathlib import Path
import nbformat as nbf


def make_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "accelerator": "GPU",
        "colab": {"name": "CrossSpan_mmBERT_Colab_Full.ipynb", "provenance": []},
    }

    cells = [
        nbf.v4.new_markdown_cell(
            "# CrossSpan-mmBERT — Full Training & v3/v4 Ablation on Google Colab Pro (L4 24GB / A100 40GB)\n\n"
            "Notebook này chạy tái lập **100% mô hình mã nguồn mở (`$0 API`)** trên branch `exp/kaggle-overnight` (fallback `main`):\n"
            "- **Benchmark #1:** `s-nlp/PsiloQA` (14 ngôn ngữ: `63,792` train / `3,355` val / `2,897` locked test)\n"
            "- **Benchmark #2:** `wandb/RAGTruth-processed` (EN: `13,584` inner train / `1,506` source-grouped dev / `2,700` locked test)\n"
            "- **Progression:** `A0` → `A1 v2` → `A3 v3 Adaptive` → `A4 v3 Adaptive` → `A5 v3 L_CF` → `A4 v3 MSD+WordCons+LLRD` → `A4 v3 LayerMix` → **`A4 v4 Calibrated (L_max=48, bias=-7.5)`**\n"
            "- Tự động xuất `--save_dev_preds`, chạy `analyze_round.py --cv` (5-fold OOF post-process) và `significance.py` (paired bootstrap `n=1000, seed=42`).\n\n"
            "> Lưu ý: Chọn Runtime → **Change runtime type → L4 GPU (hoặc A100 GPU)** trước khi chạy."
        ),
        nbf.v4.new_code_cell(
            "!nvidia-smi\n"
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n"
            "import os\n"
            "os.environ['HF_HOME'] = '/tmp/hf_cache'\n"
            "os.environ['DISABLE_SAFETENSORS_CONVERSION'] = '1'\n"
            "os.environ['TQDM_DISABLE'] = '1'\n"
            "CKPT_ROOT = '/content/drive/MyDrive/Thesis_CrossSpan_mmBERT_v3'\n"
            "os.makedirs(f'{CKPT_ROOT}/results', exist_ok=True)\n"
            "print('Drive output root:', CKPT_ROOT)"
        ),
        nbf.v4.new_code_cell(
            "# Clone repo & checkout exp/kaggle-overnight (fallback main)\n"
            "import os\n"
            "REPO_DIR = '/content/Thesis'\n"
            "if not os.path.exists(REPO_DIR):\n"
            "    !git clone https://github.com/Kiendo321/Thesis.git /content/Thesis\n"
            "%cd /content/Thesis\n"
            "!git fetch origin\n"
            "!git checkout exp/kaggle-overnight 2>/dev/null || git checkout main\n"
            "!git pull --ff-only || true\n"
            "!pip install -q 'transformers>=4.48.0,<5.0.0' 'datasets>=3.0.0' 'accelerate>=1.0.0' safetensors pyyaml scikit-learn scipy tqdm pyarrow matplotlib nbformat"
        ),
        nbf.v4.new_code_cell(
            "# Tải dữ liệu gốc & dựng split chống rò rỉ theo source_hash (KHÔNG đụng test)\n"
            "!python -m src.span_detection.download_and_audit\n"
            "!python -m src.span_detection.data\n"
            "!pytest -q tests/test_span_detection.py"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Full `RAGTruth` (`13,584` train / `1,506` zero-overlap dev, ~20–30 phút/run trên L4)"
        ),
        nbf.v4.new_code_cell(
            "import subprocess, os\n"
            "configs = [\n"
            "    ('A0', 'experiments/configs/span_a0_baseline.yaml'),\n"
            "    ('A1_v2', 'experiments/configs/span_a1_soft_iou.yaml'),\n"
            "    ('A3_v3', 'experiments/configs/span_a3_v3_adaptive.yaml'),\n"
            "    ('A4_v3', 'experiments/configs/span_a4_v3_adaptive.yaml'),\n"
            "    ('A5_v3_CF', 'experiments/configs/span_a5_v3_cf.yaml'),\n"
            "    ('A4_v3_MSD_WC', 'experiments/configs/span_a4_v3_msd_wc.yaml'),\n"
            "    ('A4_v3_LayerMix', 'experiments/configs/span_a4_v3_layermix.yaml'),\n"
            "    ('A4_v4_Calib_L48', 'experiments/configs/span_a4_v4_calibrated.yaml'),\n"
            "]\n"
            "for tag, cfg in configs:\n"
            "    out_json = f'{CKPT_ROOT}/results/ragtruth_full_{tag}_seed42.json'\n"
            "    out_preds = f'{CKPT_ROOT}/results/ragtruth_full_{tag}_seed42_dev_preds.jsonl'\n"
            "    if os.path.exists(out_json):\n"
            "        print(f'Skip {tag} (exists): {out_json}')\n"
            "        continue\n"
            "    cmd = [\n"
            "        'python', '-m', 'src.span_detection.train',\n"
            "        '--dataset', 'ragtruth', '--mode', 'full',\n"
            "        '--config', cfg, '--seed', '42',\n"
            "        '--epochs', '3', '--batch_size', '8', '--grad_accum', '2', '--max_length', '1536',\n"
            "        '--save_dev_preds', out_preds, '--output_json', out_json,\n"
            "    ]\n"
            "    print('Running:', ' '.join(cmd))\n"
            "    subprocess.run(cmd, check=True)"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Full `PsiloQA` (`63,792` train / `3,355` val, ~45–60 phút/run trên L4)"
        ),
        nbf.v4.new_code_cell(
            "ps_configs = [\n"
            "    ('A0', 'experiments/configs/span_a0_baseline.yaml'),\n"
            "    ('A1_v2', 'experiments/configs/span_a1_soft_iou.yaml'),\n"
            "    ('A3_v3', 'experiments/configs/span_a3_v3_adaptive.yaml'),\n"
            "    ('A4_v3_MSD_WC', 'experiments/configs/span_a4_v3_msd_wc.yaml'),\n"
            "    ('A4_v4_Calib_L48', 'experiments/configs/span_a4_v4_calibrated.yaml'),\n"
            "]\n"
            "for tag, cfg in ps_configs:\n"
            "    out_json = f'{CKPT_ROOT}/results/psiloqa_full_{tag}_seed42.json'\n"
            "    out_preds = f'{CKPT_ROOT}/results/psiloqa_full_{tag}_seed42_dev_preds.jsonl'\n"
            "    if os.path.exists(out_json):\n"
            "        print(f'Skip {tag} (exists): {out_json}')\n"
            "        continue\n"
            "    cmd = [\n"
            "        'python', '-m', 'src.span_detection.train',\n"
            "        '--dataset', 'psiloqa', '--mode', 'full',\n"
            "        '--config', cfg, '--seed', '42',\n"
            "        '--epochs', '3', '--batch_size', '8', '--grad_accum', '2', '--max_length', '1536',\n"
            "        '--save_dev_preds', out_preds, '--output_json', out_json,\n"
            "    ]\n"
            "    print('Running:', ' '.join(cmd))\n"
            "    subprocess.run(cmd, check=True)"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Phân tích Chẩn đoán, 5-Fold OOF Post-Processing & Kiểm định Paired Bootstrap"
        ),
        nbf.v4.new_code_cell(
            "!python -m src.span_detection.analyze_round {CKPT_ROOT}/results --cv --out_json {CKPT_ROOT}/results/summary_cv.json\n"
            "!python -m src.span_detection.significance --dataset ragtruth "
            "--base {CKPT_ROOT}/results/ragtruth_full_A0_seed42_dev_preds.jsonl "
            "--cand {CKPT_ROOT}/results/ragtruth_full_A4_v4_Calib_L48_seed42_dev_preds.jsonl "
            "--n_boot 1000 --seed 42 --output_json {CKPT_ROOT}/results/sig_rt_v4_vs_a0.json || true\n"
            "!python -m src.span_detection.significance --dataset psiloqa "
            "--base {CKPT_ROOT}/results/psiloqa_full_A0_seed42_dev_preds.jsonl "
            "--cand {CKPT_ROOT}/results/psiloqa_full_A4_v4_Calib_L48_seed42_dev_preds.jsonl "
            "--n_boot 1000 --seed 42 --output_json {CKPT_ROOT}/results/sig_ps_v4_vs_a0.json || true"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Chạy Đa Hạt Giống (Multi-Seed: 43, 44) cho Champion vs `A0`"
        ),
        nbf.v4.new_code_cell(
            "CHAMP_TAG, CHAMP_CFG = 'A4_v4_Calib_L48', 'experiments/configs/span_a4_v4_calibrated.yaml'\n"
            "for ds in ['ragtruth', 'psiloqa']:\n"
            "    for tag, cfg in [('A0', 'experiments/configs/span_a0_baseline.yaml'), (CHAMP_TAG, CHAMP_CFG)]:\n"
            "        for seed in [43, 44]:\n"
            "            out_json = f'{CKPT_ROOT}/results/{ds}_full_{tag}_seed{seed}.json'\n"
            "            out_preds = f'{CKPT_ROOT}/results/{ds}_full_{tag}_seed{seed}_dev_preds.jsonl'\n"
            "            if os.path.exists(out_json):\n"
            "                continue\n"
            "            cmd = [\n"
            "                'python', '-m', 'src.span_detection.train',\n"
            "                '--dataset', ds, '--mode', 'full',\n"
            "                '--config', cfg, '--seed', str(seed),\n"
            "                '--epochs', '3', '--batch_size', '8', '--grad_accum', '2', '--max_length', '1536',\n"
            "                '--save_dev_preds', out_preds, '--output_json', out_json,\n"
            "            ]\n"
            "            print('Running:', ' '.join(cmd))\n"
            "            subprocess.run(cmd, check=True)"
        ),
    ]
    nb.cells = cells
    return nb


def main() -> None:
    out = Path("notebooks/CrossSpan_mmBERT_Colab_Full.ipynb")
    out.parent.mkdir(parents=True, exist_ok=True)
    nb = make_notebook()
    nbf.validate(nb)
    nbf.write(nb, str(out))
    print(f"Validated & saved {out} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
