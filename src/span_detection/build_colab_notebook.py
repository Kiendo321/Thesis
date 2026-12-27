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
            "# CrossSpan-mmBERT — Full Training on Google Colab Pro (L4 24GB / A100 40GB)\n\n"
            "Notebook này chạy tái lập **100% mô hình mã nguồn mở (`$0 API`)** cho khóa luận:\n"
            "- **Benchmark #1:** `s-nlp/PsiloQA` (14 ngôn ngữ: `63,792` train / `3,355` val / `2,897` locked test)\n"
            "- **Benchmark #2:** `ParticleMedia/RAGTruth` (EN: `13,590` inner train / `1,500` source-grouped dev / `2,700` locked test)\n"
            "- **Ablation:** `A0` (Baseline BCE) → `A1` (+Focal/Soft-IoU) → `A2` (+Cross-Verify) → `A3` (+Word-Aware & Biaffine) → `A4` (+Response Gate Full)\n\n"
            "> Lưu ý: Chọn Runtime → **Change runtime type → L4 GPU (hoặc A100 GPU)** trước khi chạy."
        ),
        nbf.v4.new_code_cell(
            "!nvidia-smi\n"
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n"
            "import os\n"
            "CKPT_ROOT = '/content/drive/MyDrive/Thesis_CrossSpan_mmBERT'\n"
            "os.makedirs(CKPT_ROOT, exist_ok=True)\n"
            "os.makedirs(f'{CKPT_ROOT}/results', exist_ok=True)\n"
            "print('Drive output root:', CKPT_ROOT)"
        ),
        nbf.v4.new_code_cell(
            "# Clone repo (hoặc pull mới nhất nếu đã clone)\n"
            "import os\n"
            "REPO_DIR = '/content/Thesis'\n"
            "if not os.path.exists(REPO_DIR):\n"
            "    !git clone https://github.com/Kiendo321/Thesis.git /content/Thesis\n"
            "%cd /content/Thesis\n"
            "!git pull origin main || true\n"
            "!pip install -q 'transformers>=4.48.0,<5.0.0' 'datasets>=3.0.0' 'accelerate>=1.0.0' safetensors pyyaml scikit-learn scipy tqdm pyarrow"
        ),
        nbf.v4.new_code_cell(
            "# Tải dữ liệu gốc (nếu chưa có) & dựng split chống rò rỉ theo source_hash\n"
            "!python src/span_detection/download_and_audit.py\n"
            "!python src/span_detection/data.py"
        ),
        nbf.v4.new_code_cell(
            "# Chạy unit test nhanh kiểm tra metrics, losses & forward/backward A0..A4\n"
            "!pytest -q tests/test_span_detection.py"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Full Ablation trên `RAGTruth` (13,590 train / 1,500 dev, ~30–40 phút/run trên L4)"
        ),
        nbf.v4.new_code_cell(
            "import subprocess, os\n"
            "configs = [\n"
            "    ('A0', 'experiments/configs/span_a0_baseline.yaml'),\n"
            "    ('A1', 'experiments/configs/span_a1_soft_iou.yaml'),\n"
            "    ('A2', 'experiments/configs/span_a2_cross_verify.yaml'),\n"
            "    ('A3', 'experiments/configs/span_a3_word_biaffine.yaml'),\n"
            "    ('A4', 'experiments/configs/span_a4_full.yaml'),\n"
            "]\n"
            "for tag, cfg in configs:\n"
            "    out_json = f'{CKPT_ROOT}/results/ragtruth_full_{tag}_seed42.json'\n"
            "    ckpt = f'{CKPT_ROOT}/ragtruth_full_{tag}_seed42.pt'\n"
            "    if os.path.exists(out_json):\n"
            "        print(f'Skip {tag} (already exists): {out_json}')\n"
            "        continue\n"
            "    cmd = [\n"
            "        'python', '-m', 'src.span_detection.train',\n"
            "        '--dataset', 'ragtruth', '--mode', 'full',\n"
            "        '--config', cfg, '--seed', '42',\n"
            "        '--epochs', '5', '--batch_size', '4', '--grad_accum', '4', '--max_length', '2048',\n"
            "        '--save_ckpt', ckpt, '--output_json', out_json,\n"
            "    ]\n"
            "    print('Running:', ' '.join(cmd))\n"
            "    subprocess.run(cmd, check=True)"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Full Ablation trên `PsiloQA` (63,792 train / 3,355 val, ~1.1–1.5 giờ/run trên L4)"
        ),
        nbf.v4.new_code_cell(
            "for tag, cfg in configs:\n"
            "    out_json = f'{CKPT_ROOT}/results/psiloqa_full_{tag}_seed42.json'\n"
            "    ckpt = f'{CKPT_ROOT}/psiloqa_full_{tag}_seed42.pt'\n"
            "    if os.path.exists(out_json):\n"
            "        print(f'Skip {tag} (already exists): {out_json}')\n"
            "        continue\n"
            "    cmd = [\n"
            "        'python', '-m', 'src.span_detection.train',\n"
            "        '--dataset', 'psiloqa', '--mode', 'full',\n"
            "        '--config', cfg, '--seed', '42',\n"
            "        '--epochs', '5', '--batch_size', '4', '--grad_accum', '4', '--max_length', '2048',\n"
            "        '--save_ckpt', ckpt, '--output_json', out_json,\n"
            "    ]\n"
            "    print('Running:', ' '.join(cmd))\n"
            "    subprocess.run(cmd, check=True)"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Chạy Đa Hạt Giống (Multi-Seed: 43, 44) cho `A0` và `A4` (Kiểm định Ý nghĩa Thống kê)"
        ),
        nbf.v4.new_code_cell(
            "for ds in ['ragtruth', 'psiloqa']:\n"
            "    for tag, cfg in [('A0', 'experiments/configs/span_a0_baseline.yaml'), ('A4', 'experiments/configs/span_a4_full.yaml')]:\n"
            "        for seed in [43, 44]:\n"
            "            out_json = f'{CKPT_ROOT}/results/{ds}_full_{tag}_seed{seed}.json'\n"
            "            if os.path.exists(out_json):\n"
            "                continue\n"
            "            cmd = [\n"
            "                'python', '-m', 'src.span_detection.train',\n"
            "                '--dataset', ds, '--mode', 'full',\n"
            "                '--config', cfg, '--seed', str(seed),\n"
            "                '--epochs', '5', '--batch_size', '4', '--grad_accum', '4', '--max_length', '2048',\n"
            "                '--output_json', out_json,\n"
            "            ]\n"
            "            print('Running:', ' '.join(cmd))\n"
            "            subprocess.run(cmd, check=True)"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Tổng hợp Bảng Kết quả & Xuất Tóm tắt JSON"
        ),
        nbf.v4.new_code_cell(
            "import json, glob, pandas as pd\n"
            "rows = []\n"
            "for p in sorted(glob.glob(f'{CKPT_ROOT}/results/*.json')):\n"
            "    d = json.load(open(p))\n"
            "    fv = (d.get('final_val') or {}).get('tuned_dev') or {}\n"
            "    row = {'dataset': d['dataset'], 'name': d['name'], 'seed': d['seed'], 'vram_gb': d['peak_vram_gb'], 'sec': d['total_sec']}\n"
            "    if d['dataset'] == 'psiloqa':\n"
            "        row.update({'mean_iou': round(fv.get('mean_iou', 0)*100, 2), 'mean_ap': round(fv.get('mean_ap', 0)*100, 2), 'gap': round(fv.get('ap_minus_iou', 0)*100, 2), 'weak4_iou': round(fv.get('weak4_iou', 0)*100, 2)})\n"
            "    else:\n"
            "        row.update({'span_f1': round(fv.get('span_f1', 0)*100, 2), 'example_f1': round(fv.get('example_f1', 0)*100, 2), 'precision': round(fv.get('span_precision', 0)*100, 2), 'recall': round(fv.get('span_recall', 0)*100, 2)})\n"
            "    rows.append(row)\n"
            "df = pd.DataFrame(rows)\n"
            "display(df)\n"
            "df.to_csv(f'{CKPT_ROOT}/results/summary_full.csv', index=False)"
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
