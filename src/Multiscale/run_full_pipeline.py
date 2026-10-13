"""
Full Training Pipeline - Run Everything Unattended
Train vanilla SNN → Train distilled SNN → Compare → Generate reports

Cross-platform (Linux/Windows) with automatic GPU scaling.
Just run: python run_full_pipeline.py
"""

import os
import sys
import subprocess
import datetime
import json
import shutil
from pathlib import Path
import logging
import yaml

# Add to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import setup_logger, auto_configure_training


class FullPipeline:
    """
    Orchestrates complete training and evaluation pipeline.
    Automatically scales to available GPU (4GB RTX 3050 → 24GB RTX 4090).
    """
    
    def __init__(self, config_path: str, dataset: str = "ucf101"):
        """
        Initialize pipeline with automatic GPU scaling.
        
        Args:
            config_path: Path to config file
            dataset: Dataset name
        """
        self.original_config_path = config_path
        self.dataset = dataset
        
        # Create timestamped output directory
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(f"experiments/{dataset}_{timestamp}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup subdirectories
        self.logs_dir = self.output_dir / "logs"
        self.checkpoints_dir = self.output_dir / "checkpoints"
        self.results_dir = self.output_dir / "results"
        self.plots_dir = self.output_dir / "plots"
        
        for d in [self.logs_dir, self.checkpoints_dir, self.results_dir, self.plots_dir]:
            d.mkdir(exist_ok=True)
        
        # Setup logging
        log_file = self.logs_dir / "pipeline.log"
        setup_logger(log_file=str(log_file))
        self.logger = logging.getLogger("KD_SNN")
        
        # Pipeline state
        self.state_file = self.output_dir / "pipeline_state.json"
        self.state = self.load_state()
        
        self.logger.info("="*80)
        self.logger.info("Full Pipeline Initialized")
        self.logger.info(f"Output Directory: {self.output_dir}")
        self.logger.info(f"Dataset: {dataset}")
        self.logger.info("="*80)
        
        # ============================================================
        # AUTO-CONFIGURE based on GPU
        # ============================================================
        self._auto_configure_for_gpu()
    
    def load_state(self) -> dict:
        """Load pipeline state from file."""
        if self.state_file.exists():
            with open(self.state_file, 'r') as f:
                return json.load(f)
        return {
            'vanilla_completed': False,
            'teacher_completed': False,
            'distillation_completed': False,
            'comparison_completed': False,
            'start_time': None,
            'end_time': None
        }
    
    def save_state(self):
        """Save pipeline state."""
        with open(self.state_file, 'w') as f:
            json.dump(self.state, f, indent=2)
    
    def _auto_configure_for_gpu(self):
        """
        Auto-configure training parameters based on detected GPU.
        Scales batch size, workers, etc. for optimal performance.
        RESPECTS user config if batch_size is already set conservatively.
        """
        import torch
        
        self.logger.info("")
        self.logger.info("="*80)
        self.logger.info("🔧 CHECKING HARDWARE CONFIGURATION")
        self.logger.info("="*80)
        
        # Load original config
        with open(self.original_config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Log GPU info
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            self.logger.info(f"Detected GPU: {gpu_name} ({gpu_mem:.1f} GB)")
            self.state['gpu_name'] = gpu_name
            self.state['gpu_memory_gb'] = round(gpu_mem, 2)
        else:
            self.logger.info("No GPU detected - running on CPU")
            self.state['gpu_name'] = "CPU"
            self.state['gpu_memory_gb'] = 0
        
        # Check if user config has conservative batch size - RESPECT IT
        user_batch_size = config['training'].get('batch_size', 32)
        user_grad_accum = config['training'].get('gradient_accumulation_steps', 1)
        
        # If user already has conservative settings (batch_size <= 8), don't override
        if user_batch_size <= 8:
            self.logger.info(f"Using USER config (batch_size={user_batch_size} is already conservative)")
            self.config = config
        else:
            # Auto-configure with VERY conservative defaults for distillation
            self.logger.info("Auto-configuring with conservative settings for distillation...")
            config['training']['batch_size'] = 4  # Very conservative
            config['training']['gradient_accumulation_steps'] = 8  # Effective = 32
            config['training']['num_workers'] = min(4, config['training'].get('num_workers', 4))
            self.config = config
        
        # Save config to experiment folder
        self.config_path = self.output_dir / "optimized_config.yaml"
        with open(self.config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        self.config_path = str(self.config_path)
        
        # Store settings in state
        self.state['optimized_settings'] = {
            'batch_size': self.config['training']['batch_size'],
            'gradient_accumulation_steps': self.config['training']['gradient_accumulation_steps'],
            'effective_batch_size': self.config['training']['batch_size'] * self.config['training']['gradient_accumulation_steps'],
            'num_workers': self.config['training']['num_workers'],
            'frames_per_clip': self.config['dataset']['frames_per_clip'],
            'crop_size': self.config['preprocessing']['crop_size']
        }
        self.save_state()
        
        self.logger.info("")
        self.logger.info("Config saved to experiment folder")
        self.logger.info(f"  Batch Size: {self.config['training']['batch_size']}")
        self.logger.info(f"  Effective Batch: {self.state['optimized_settings']['effective_batch_size']}")
        self.logger.info(f"  Workers: {self.config['training']['num_workers']}")
        self.logger.info("="*80)
        self.logger.info("")
    
    def run_command(self, cmd: list, log_file: str, step_name: str) -> bool:
        """
        Run a command and log output while showing tqdm progress bars.
        
        Args:
            cmd: Command list
            log_file: Log file path
            step_name: Step name for logging
            
        Returns:
            True if successful, False otherwise
        """
        self.logger.info(f"Starting: {step_name}")
        self.logger.info(f"Command: {' '.join(cmd)}")
        
        try:
            # Open log file
            with open(log_file, 'w', encoding='utf-8') as f:
                # Run process WITHOUT capturing stdout (let tqdm display)
                # But capture stderr and also duplicate to file
                process = subprocess.Popen(
                    cmd,
                    stdout=sys.stdout,  # Direct to console (tqdm works!)
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                    universal_newlines=True
                )
                
                # Read stderr in real-time and log
                if process.stderr:
                    for line in process.stderr:
                        f.write(line)
                        f.flush()
                        # Log errors to main logger
                        if "error" in line.lower() or "failed" in line.lower():
                            self.logger.error(line.strip())
                
                process.wait()
                
                if process.returncode == 0:
                    self.logger.info(f"[SUCCESS] {step_name} completed successfully")
                    return True
                else:
                    self.logger.error(f"[FAILED] {step_name} failed with return code {process.returncode}")
                    return False
                    
        except Exception as e:
            self.logger.error(f"[FAILED] {step_name} failed with exception: {e}")
            return False
    
    def step_1_train_vanilla(self) -> bool:
        """Step 1: Train vanilla SNN baseline."""
        if self.state['vanilla_completed']:
            self.logger.info("[SKIP] Vanilla SNN already completed, skipping...")
            return True
        
        self.logger.info("\n" + "="*80)
        self.logger.info("STEP 1/4: Training Vanilla SNN (Baseline)")
        self.logger.info("="*80)
        
        cmd = [
            sys.executable,
            "training/train_vanilla.py",
            "--config", self.config_path,
            "--dataset", self.dataset
        ]
        
        log_file = self.logs_dir / "vanilla_training.log"
        success = self.run_command(cmd, str(log_file), "Vanilla SNN Training")
        
        if success:
            # Copy checkpoints
            src_ckpt = Path(f"checkpoints/vanilla_{self.dataset}")
            if src_ckpt.exists():
                dst_ckpt = self.checkpoints_dir / "vanilla"
                shutil.copytree(src_ckpt, dst_ckpt, dirs_exist_ok=True)
                self.logger.info(f"Copied checkpoints to {dst_ckpt}")
            
            self.state['vanilla_completed'] = True
            self.save_state()
        
        return success
    
    def _set_teacher_checkpoint(self, checkpoint_path: Path):
        """Point the experiment config at the fine-tuned teacher."""
        self.config['model']['teacher']['checkpoint'] = str(checkpoint_path)
        with open(self.config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        self.logger.info(f"Teacher checkpoint set to {checkpoint_path}")

    def step_2_train_teacher(self) -> bool:
        """Step 2: Fine-tune the MViT teacher (its new classification head starts untrained)."""
        existing = self.config['model']['teacher'].get('checkpoint')
        if existing and Path(existing).exists():
            self.logger.info(f"[SKIP] Using existing teacher checkpoint: {existing}")
            return True
        if self.state.get('teacher_completed'):
            self.logger.info("[SKIP] Teacher fine-tuning already completed, skipping...")
            self._set_teacher_checkpoint(self.checkpoints_dir / "teacher" / "best_model.pth")
            return True

        self.logger.info("\n" + "="*80)
        self.logger.info("STEP 2/4: Fine-tuning MViT Teacher")
        self.logger.info("="*80)

        cmd = [
            sys.executable,
            "training/train_teacher.py",
            "--config", self.config_path,
            "--dataset", self.dataset
        ]

        log_file = self.logs_dir / "teacher_finetuning.log"
        success = self.run_command(cmd, str(log_file), "Teacher Fine-tuning")

        if success:
            # Copy only the best teacher (MViT checkpoints are large)
            src_ckpt = Path(f"checkpoints/teacher_{self.dataset}") / "best_model.pth"
            if not src_ckpt.exists():
                self.logger.error(f"[ERROR] Teacher checkpoint not found: {src_ckpt}")
                return False
            dst_dir = self.checkpoints_dir / "teacher"
            dst_dir.mkdir(exist_ok=True)
            shutil.copy2(src_ckpt, dst_dir / "best_model.pth")
            self.logger.info(f"Copied teacher checkpoint to {dst_dir}")
            self._set_teacher_checkpoint(dst_dir / "best_model.pth")

            self.state['teacher_completed'] = True
            self.save_state()

        return success

    def step_3_train_distillation(self) -> bool:
        """Step 3: Train distilled SNN."""
        if self.state['distillation_completed']:
            self.logger.info("[SKIP] Distillation already completed, skipping...")
            return True

        self.logger.info("\n" + "="*80)
        self.logger.info("STEP 3/4: Training Distilled SNN (with Knowledge Distillation)")
        self.logger.info("="*80)
        
        cmd = [
            sys.executable,
            "training/train_distillation.py",
            "--config", self.config_path,
            "--dataset", self.dataset
        ]
        
        log_file = self.logs_dir / "distillation_training.log"
        success = self.run_command(cmd, str(log_file), "Distillation Training")
        
        if success:
            # Copy checkpoints
            src_ckpt = Path(f"checkpoints/distilled_{self.dataset}")
            if src_ckpt.exists():
                dst_ckpt = self.checkpoints_dir / "distilled"
                shutil.copytree(src_ckpt, dst_ckpt, dirs_exist_ok=True)
                self.logger.info(f"Copied checkpoints to {dst_ckpt}")
            
            self.state['distillation_completed'] = True
            self.save_state()
        
        return success
    
    def step_4_run_comparison(self) -> bool:
        """Step 4: Run comprehensive comparison and evaluation."""
        if self.state['comparison_completed']:
            self.logger.info("[SKIP] Comparison already completed, skipping...")
            return True

        self.logger.info("\n" + "="*80)
        self.logger.info("STEP 4/4: Running Comprehensive Comparison & Evaluation")
        self.logger.info("="*80)
        
        # Get checkpoint paths
        vanilla_ckpt = self.checkpoints_dir / "vanilla" / "best_model.pth"
        distilled_ckpt = self.checkpoints_dir / "distilled" / "best_model.pth"
        
        if not vanilla_ckpt.exists() or not distilled_ckpt.exists():
            self.logger.error("[ERROR] Checkpoint files not found!")
            return False
        
        cmd = [
            sys.executable,
            "examples/run_comparison.py",
            "--vanilla", str(vanilla_ckpt),
            "--distilled", str(distilled_ckpt),
            "--config", self.config_path,
            "--dataset", self.dataset,
            "--output", str(self.results_dir)
        ]
        
        log_file = self.logs_dir / "comparison.log"
        success = self.run_command(cmd, str(log_file), "Comparison & Evaluation")
        
        if success:
            # Copy generated plots
            src_plots = Path("outputs/comparison")
            if src_plots.exists():
                for plot_file in src_plots.glob("*.png"):
                    shutil.copy(plot_file, self.plots_dir)
                self.logger.info(f"Copied plots to {self.plots_dir}")
            
            self.state['comparison_completed'] = True
            self.save_state()
        
        return success
    
    def generate_summary_report(self):
        """Generate final summary report."""
        self.logger.info("\n" + "="*80)
        self.logger.info("Generating Summary Report")
        self.logger.info("="*80)
        
        report_path = self.output_dir / "SUMMARY_REPORT.md"
        
        # Load results if available
        results_file = self.results_dir / "comparison_results.json"
        results = {}
        if results_file.exists():
            with open(results_file, 'r') as f:
                results = json.load(f)
        
        # Generate report
        with open(report_path, 'w') as f:
            f.write(f"# SNN Knowledge Distillation - Experiment Report\n\n")
            f.write(f"**Date:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Dataset:** {self.dataset.upper()}\n")
            f.write(f"**Output Directory:** `{self.output_dir}`\n\n")
            
            f.write("---\n\n")
            f.write("## Results Summary\n\n")
            
            if results:
                f.write("### Model Comparison\n\n")
                f.write("| Metric | Vanilla SNN | Distilled SNN | Improvement |\n")
                f.write("|--------|-------------|---------------|-------------|\n")
                
                vanilla = results.get('vanilla', {})
                distilled = results.get('distilled', {})
                
                # Accuracy
                v_acc = vanilla.get('accuracy', 0)
                d_acc = distilled.get('accuracy', 0)
                f.write(f"| Accuracy | {v_acc:.2f}% | {d_acc:.2f}% | **+{d_acc-v_acc:.2f}%** |\n")
                
                # Energy
                v_energy = vanilla.get('energy', 0)
                d_energy = distilled.get('energy', 0)
                f.write(f"| Energy (J) | {v_energy:.4f} | {d_energy:.4f} | {((d_energy-v_energy)/v_energy*100):.1f}% |\n")
                
                # Spike rate
                v_spike = vanilla.get('spike_rate', 0)
                d_spike = distilled.get('spike_rate', 0)
                f.write(f"| Spike Rate | {v_spike:.3f} | {d_spike:.3f} | {((d_spike-v_spike)/v_spike*100):.1f}% |\n")
                
                f.write("\n")
            
            f.write("## Output Structure\n\n")
            f.write("```\n")
            f.write(f"{self.output_dir.name}/\n")
            f.write("├── checkpoints/\n")
            f.write("│   ├── vanilla/          # Vanilla SNN checkpoints\n")
            f.write("│   └── distilled/        # Distilled SNN checkpoints\n")
            f.write("├── logs/\n")
            f.write("│   ├── pipeline.log      # Master pipeline log\n")
            f.write("│   ├── vanilla_training.log\n")
            f.write("│   ├── distillation_training.log\n")
            f.write("│   └── comparison.log\n")
            f.write("├── results/\n")
            f.write("│   ├── comparison_results.json\n")
            f.write("│   └── comparison_report.md\n")
            f.write("├── plots/\n")
            f.write("│   ├── training_curves.png\n")
            f.write("│   ├── metrics_comparison.png\n")
            f.write("│   └── confusion_matrix.png\n")
            f.write("└── SUMMARY_REPORT.md    # This file\n")
            f.write("```\n\n")
            
            f.write("## Next Steps\n\n")
            f.write("1. Review plots in `plots/` directory\n")
            f.write("2. Check detailed results in `results/comparison_report.md`\n")
            f.write("3. Use best model from `checkpoints/distilled/best_model.pth`\n")
            f.write("4. Deploy using `inference.py` script\n\n")
            
            f.write("---\n\n")
            f.write("*Generated by SNN Knowledge Distillation Pipeline*\n")
        
        self.logger.info(f"[SUCCESS] Summary report saved to {report_path}")
    
    def run(self):
        """Run the full pipeline."""
        self.state['start_time'] = datetime.datetime.now().isoformat()
        self.save_state()
        
        try:
            # Step 1: Vanilla training
            if not self.step_1_train_vanilla():
                self.logger.error("Pipeline failed at Step 1: Vanilla Training")
                return False
            
            # Step 2: Teacher fine-tuning
            if not self.step_2_train_teacher():
                self.logger.error("Pipeline failed at Step 2: Teacher Fine-tuning")
                return False

            # Step 3: Distillation training
            if not self.step_3_train_distillation():
                self.logger.error("Pipeline failed at Step 3: Distillation Training")
                return False

            # Step 4: Comparison
            if not self.step_4_run_comparison():
                self.logger.error("Pipeline failed at Step 4: Comparison")
                return False
            
            # Generate summary
            self.generate_summary_report()
            
            self.state['end_time'] = datetime.datetime.now().isoformat()
            self.save_state()
            
            # Final success message
            self.logger.info("\n" + "="*80)
            self.logger.info("*** PIPELINE COMPLETED SUCCESSFULLY! ***")
            self.logger.info("="*80)
            self.logger.info(f"All results saved to: {self.output_dir}")
            self.logger.info(f"Summary report: {self.output_dir / 'SUMMARY_REPORT.md'}")
            self.logger.info("="*80)
            
            return True
            
        except KeyboardInterrupt:
            self.logger.warning("\n[WARNING] Pipeline interrupted by user")
            self.save_state()
            return False
        except Exception as e:
            self.logger.error(f"\n[FAILED] Pipeline failed with exception: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            self.save_state()
            return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Full Training Pipeline")
    parser.add_argument('--config', type=str, default='configs/ucf101_config.yaml',
                        help="Path to config file")
    parser.add_argument('--dataset', type=str, default='ucf101',
                        choices=['ucf101', 'kinetics400'],
                        help="Dataset name")
    
    args = parser.parse_args()
    
    # Run pipeline
    pipeline = FullPipeline(args.config, args.dataset)
    success = pipeline.run()
    
    sys.exit(0 if success else 1)
