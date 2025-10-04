import subprocess
import os
import tempfile
import shutil
import json
from PIL import Image

def create_dummy_data(data_dir):
    """Creates dummy data for testing."""
    # Create dummy image
    img = Image.new('RGB', (60, 30), color='red')
    img.save(os.path.join(data_dir, 'dummy.jpg'), 'jpeg')

    # Create dummy json
    dummy_data = [
        {
            "path": "dummy.jpg",
            "height": 448,
            "width": 448,
            "heads": [
                {
                    "bbox_norm": [0.1, 0.2, 0.5, 0.7],
                    "bbox": [44.8, 89.6, 224.0, 313.6],
                    "gazex_norm": [0.5],
                    "gazey_norm": [0.5],
                    "gazex": [224.0],
                    "gazey": [224.0],
                    "inout": 1
                }
            ]
        }
    ]
    with open(os.path.join(data_dir, 'train_preprocessed.json'), 'w') as f:
        json.dump(dummy_data, f)
    with open(os.path.join(data_dir, 'test_preprocessed.json'), 'w') as f:
        json.dump(dummy_data, f)

def test_training_and_evaluation_pipelines():
    """
    Tests the training and evaluation pipelines and generates a dummy checkpoint.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = os.path.join(tmpdir, "data")
        ckpt_save_dir = "checkpoints"
        exp_name = "dummy_dinov3_vitb16"
        exp_dir = os.path.join(ckpt_save_dir, exp_name)

        os.makedirs(data_path, exist_ok=True)
        os.makedirs(exp_dir, exist_ok=True)

        create_dummy_data(data_path)

        # Set PYTHONPATH to include the project root
        env = os.environ.copy()
        env["PYTHONPATH"] = "."

        # Test training and generate checkpoint
        train_command = [
            "python", "scripts/train_gazefollow.py",
            "--model_name", "gazelle_dinov3_vitb16",
            "--data_path", data_path,
            "--ckpt_save_dir", ckpt_save_dir,
            "--exp_name", exp_name,
            "--max_epochs", "1",
            "--log_iter", "1",
            "--no_wandb",
            "--no_timestamp"
        ]
        train_result = subprocess.run(train_command, capture_output=True, text=True, env=env)
        assert train_result.returncode == 0, f"Training script failed with exit code {train_result.returncode}\\nstdout:\\n{train_result.stdout}\\nstderr:\\n{train_result.stderr}"

        ckpt_path = os.path.join(exp_dir, "epoch_0.pt")
        assert os.path.exists(ckpt_path), f"Checkpoint file not found at {ckpt_path}"

        # Test evaluation
        eval_command = [
            "python", "scripts/eval_gazefollow.py",
            "--model_name", "gazelle_dinov3_vitb16",
            "--data_path", data_path,
            "--ckpt_path", ckpt_path
        ]
        eval_result = subprocess.run(eval_command, capture_output=True, text=True, env=env)
        assert eval_result.returncode == 0, f"Evaluation script failed with exit code {eval_result.returncode}\\nstdout:\\n{eval_result.stdout}\\nstderr:\\n{eval_result.stderr}"

if __name__ == "__main__":
    test_training_and_evaluation_pipelines()
    print("Training and evaluation pipeline test passed, and dummy checkpoint generated!")