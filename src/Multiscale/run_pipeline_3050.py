"""
SNN Knowledge Distillation — Full Automated Pipeline
=====================================================
Trains Vanilla SNN → Trains Distilled SNN → Compares Everything
Optimized for RTX 3050 (4GB VRAM)

Usage:
    cd src/Multiscale
    python run_pipeline_3050.py
"""

import os
import sys
import time
import json
import yaml
import shutil
import datetime
import subprocess
import traceback
from pathlib import Path

# ═══════════════════════════════════════════════════════════════
# Terminal UI Utilities
# ═══════════════════════════════════════════════════════════════

class Colors:
    """ANSI color codes for beautiful terminal output."""
    RESET     = "\033[0m"
    BOLD      = "\033[1m"
    DIM       = "\033[2m"
    UNDERLINE = "\033[4m"
    
    # Colors
    RED       = "\033[91m"
    GREEN     = "\033[92m"
    YELLOW    = "\033[93m"
    BLUE      = "\033[94m"
    MAGENTA   = "\033[95m"
    CYAN      = "\033[96m"
    WHITE     = "\033[97m"
    GRAY      = "\033[90m"
    
    # Backgrounds
    BG_RED    = "\033[41m"
    BG_GREEN  = "\033[42m"
    BG_BLUE   = "\033[44m"
    BG_CYAN   = "\033[46m"
    BG_MAGENTA = "\033[45m"


def banner():
    """Print the startup banner."""
    print(f"""
{Colors.CYAN}{Colors.BOLD}
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║      ░██████╗███╗░░██╗███╗░░██╗  ██╗░░██╗██████╗░           ║
    ║      ██╔════╝████╗░██║████╗░██║  ██║░██╔╝██╔══██╗           ║
    ║      ╚█████╗░██╔██╗██║██╔██╗██║  █████═╝░██║░░██║           ║
    ║      ░╚═══██╗██║╚████║██║╚████║  ██╔═██╗░██║░░██║           ║
    ║      ██████╔╝██║░╚███║██║░╚███║  ██║░╚██╗██████╔╝           ║
    ║      ╚═════╝░╚═╝░░╚══╝╚═╝░░╚══╝  ╚═╝░░╚═╝╚═════╝░           ║
    ║                                                              ║
    ║         Knowledge Distillation Training Pipeline             ║
    ║              MViT Teacher → SNN Student                      ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
{Colors.RESET}""")


def section_header(title, step=None, total=None):
    """Print a beautiful section header."""
    step_str = f"  [{step}/{total}]" if step else ""
    width = 60
    print(f"\n{Colors.BLUE}{'━' * width}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}  ▸ {title}{step_str}{Colors.RESET}")
    print(f"{Colors.BLUE}{'━' * width}{Colors.RESET}\n")


def status(msg, icon="●"):
    """Print a status message."""
    print(f"  {Colors.CYAN}{icon}{Colors.RESET}  {msg}")


def success(msg):
    """Print a success message."""
    print(f"  {Colors.GREEN}✔{Colors.RESET}  {Colors.GREEN}{msg}{Colors.RESET}")


def warning(msg):
    """Print a warning message."""
    print(f"  {Colors.YELLOW}⚠{Colors.RESET}  {Colors.YELLOW}{msg}{Colors.RESET}")


def error(msg):
    """Print an error message."""
    print(f"  {Colors.RED}✖{Colors.RESET}  {Colors.RED}{msg}{Colors.RESET}")


def info_box(items: dict, title=""):
    """Print a styled info box with key-value pairs."""
    width = 56
    print(f"\n  {Colors.DIM}┌{'─' * width}┐{Colors.RESET}")
    if title:
        print(f"  {Colors.DIM}│{Colors.RESET}  {Colors.BOLD}{title}{Colors.RESET}{' ' * (width - len(title) - 2)}{Colors.DIM}│{Colors.RESET}")
        print(f"  {Colors.DIM}├{'─' * width}┤{Colors.RESET}")
    for key, val in items.items():
        k = f"{Colors.GRAY}{key}{Colors.RESET}"
        v = f"{Colors.WHITE}{val}{Colors.RESET}"
        # Calculate padding (accounting for color codes)
        pad = width - len(key) - len(str(val)) - 5
        print(f"  {Colors.DIM}│{Colors.RESET}  {k}{'·' * max(1, pad)} {v}  {Colors.DIM}│{Colors.RESET}")
    print(f"  {Colors.DIM}└{'─' * width}┘{Colors.RESET}\n")


def progress_bar(current, total, prefix="", width=40):
    """Print an inline progress bar."""
    pct = current / total if total > 0 else 0
    filled = int(width * pct)
    bar = f"{Colors.GREEN}{'█' * filled}{Colors.DIM}{'░' * (width - filled)}{Colors.RESET}"
    print(f"\r  {prefix} {bar} {pct*100:5.1f}%", end="", flush=True)
    if current >= total:
        print()


def elapsed_str(seconds):
    """Format seconds into human-readable string."""
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    elif m > 0:
        return f"{m}m {s}s"
    return f"{s}s"


# ═══════════════════════════════════════════════════════════════
# Pipeline Core
# ═══════════════════════════════════════════════════════════════

class Pipeline:
    """Automated training pipeline for SNN Knowledge Distillation."""
    
    def __init__(self):
        self.script_dir = Path(__file__).parent.resolve()
        self.config_path = self.script_dir / "configs" / "ucf101_config_3050.yaml"
        self.timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = self.script_dir / "outputs" / f"experiment_{self.timestamp}"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Sub-directories
        self.vanilla_dir = self.results_dir / "vanilla"
        self.distilled_dir = self.results_dir / "distilled"
        self.comparison_dir = self.results_dir / "comparison"
        for d in [self.vanilla_dir, self.distilled_dir, self.comparison_dir]:
            d.mkdir(parents=True, exist_ok=True)
        
        # Load config
        with open(self.config_path) as f:
            self.config = yaml.safe_load(f)
        
        # Track timing
        self.timings = {}
    
    def detect_hardware(self):
        """Detect and display GPU information."""
        section_header("Hardware Detection", 0, 4)
        
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                info_box({
                    "GPU": gpu_name,
                    "VRAM": f"{gpu_mem:.1f} GB",
                    "CUDA": torch.version.cuda,
                    "PyTorch": torch.__version__,
                    "Mixed Precision": "Enabled (fp16)",
                    "Config": self.config_path.name,
                }, title="System Info")
                success(f"GPU detected: {gpu_name} ({gpu_mem:.1f} GB)")
                
                if gpu_mem < 3.5:
                    warning("Very low VRAM — reducing crop size to 96")
                    self.config['preprocessing']['crop_size'] = 96
                    self.config['preprocessing']['resize'] = 112
                    
            else:
                error("No GPU detected! Training will be extremely slow on CPU.")
                self.config['device'] = 'cpu'
                self.config['training']['mixed_precision'] = False
                
        except ImportError:
            error("PyTorch not installed!")
            sys.exit(1)
        
        # Display training config
        info_box({
            "Batch Size": self.config['training']['batch_size'],
            "Grad Accum Steps": self.config['training']['gradient_accumulation_steps'],
            "Effective Batch": self.config['training']['batch_size'] * self.config['training']['gradient_accumulation_steps'],
            "Epochs": self.config['training']['num_epochs'],
            "Crop Size": f"{self.config['preprocessing']['crop_size']}×{self.config['preprocessing']['crop_size']}",
            "Frames/Clip": self.config['dataset']['frames_per_clip'],
            "Learning Rate": self.config['training']['optimizer']['lr'],
            "Results Dir": str(self.results_dir.name),
        }, title="Training Configuration")
    
    def validate_data(self):
        """Validate the dataset exists and has correct structure."""
        section_header("Dataset Validation", 1, 4)
        
        data_root = (self.script_dir / self.config['dataset']['root']).resolve()
        
        if not data_root.exists():
            error(f"Dataset not found at: {data_root}")
            error("Please ensure UCF-FULL is at: data/UCF-FULL/")
            sys.exit(1)
        
        # Check splits
        splits = {}
        for split in ['train', 'test', 'val']:
            csv_file = data_root / f"{split}.csv"
            split_dir = data_root / split
            if csv_file.exists():
                # Count lines (minus header)
                with open(csv_file) as f:
                    count = sum(1 for _ in f) - 1
                splits[f"{split}.csv"] = f"{count} samples"
            elif split_dir.exists():
                count = sum(1 for _ in split_dir.rglob("*.avi")) + sum(1 for _ in split_dir.rglob("*.mp4"))
                splits[f"{split}/"] = f"{count} videos"
            else:
                warning(f"Split '{split}' not found (checked .csv and directory)")
        
        info_box(splits, title=f"Dataset: {data_root.name}")
        success("Dataset validated successfully")
    
    def run_training(self, mode="vanilla"):
        """Run a training script and capture output."""
        is_distill = (mode == "distilled")
        step_num = 3 if is_distill else 2
        label = "Distilled SNN (KD)" if is_distill else "Vanilla SNN (Baseline)"
        
        section_header(f"Training: {label}", step_num, 4)
        
        # Build command — run as script file, not module
        script = "training/train_distillation.py" if is_distill else "training/train_vanilla.py"
        cmd = [
            sys.executable, script,
            "--config", str(self.config_path),
            "--dataset", "ucf101",
        ]
        
        log_file = (self.distilled_dir if is_distill else self.vanilla_dir) / "training.log"
        
        status(f"Starting {mode} training...")
        status(f"Log file: {log_file.name}")
        status(f"Epochs: {self.config['training']['num_epochs']}", icon="⏱")
        print()
        
        start = time.time()
        
        try:
            # Run training as subprocess, streaming output
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=str(self.script_dir),
                env={**os.environ, "PYTHONUNBUFFERED": "1"}
            )
            
            with open(log_file, "w") as lf:
                epoch_count = 0
                total_epochs = self.config['training']['num_epochs']
                
                for line in process.stdout:
                    lf.write(line)
                    lf.flush()
                    
                    # Parse epoch progress
                    if "Epoch " in line and ("Train" in line or "Acc@1" in line):
                        epoch_count += 1
                        progress_bar(
                            min(epoch_count, total_epochs), 
                            total_epochs,
                            prefix=f"  {Colors.BOLD}{mode.upper():>10}{Colors.RESET}"
                        )
                    
                    # Show important lines
                    stripped = line.strip()
                    if any(kw in stripped for kw in ["best accuracy", "Phase", "CRITICAL", "ERROR", "WARNING"]):
                        if "CRITICAL" in stripped or "ERROR" in stripped:
                            error(stripped[:80])
                        elif "WARNING" in stripped:
                            warning(stripped[:80])
                        else:
                            status(stripped[:80], icon="▸")
            
            process.wait()
            elapsed = time.time() - start
            self.timings[mode] = elapsed
            
            if process.returncode == 0:
                success(f"{label} completed in {elapsed_str(elapsed)}")
            else:
                error(f"{label} failed with exit code {process.returncode}")
                error(f"Check log: {log_file}")
                return False
                
        except Exception as e:
            error(f"Training failed: {e}")
            traceback.print_exc()
            return False
        
        # Copy checkpoints to results dir
        self._collect_checkpoints(mode)
        return True
    
    def _collect_checkpoints(self, mode):
        """Find and copy the best checkpoint to results directory."""
        target_dir = self.distilled_dir if mode == "distilled" else self.vanilla_dir
        
        # Look for checkpoints in common locations
        checkpoint_dirs = [
            self.script_dir / "checkpoints",
            self.script_dir / "runs",
            self.script_dir / "outputs",
        ]
        
        for ckpt_dir in checkpoint_dirs:
            if ckpt_dir.exists():
                for ckpt in ckpt_dir.rglob("*best*.pth"):
                    dest = target_dir / ckpt.name
                    if not dest.exists():
                        shutil.copy2(ckpt, dest)
                        status(f"Checkpoint saved: {dest.name}", icon="💾")
                for ckpt in ckpt_dir.rglob("*best*.pt"):
                    dest = target_dir / ckpt.name
                    if not dest.exists():
                        shutil.copy2(ckpt, dest)
                        status(f"Checkpoint saved: {dest.name}", icon="💾")
    
    def run_comparison(self):
        """Run comprehensive model comparison."""
        section_header("Model Comparison & Evaluation", 4, 4)
        
        status("Loading models and running evaluation...")
        
        try:
            import torch
            from evaluation.comparator import SNNComparator
            from evaluation.metrics import compute_accuracy
            
            # Find best checkpoints
            vanilla_ckpt = self._find_best_checkpoint(self.vanilla_dir)
            distilled_ckpt = self._find_best_checkpoint(self.distilled_dir)
            
            if not vanilla_ckpt or not distilled_ckpt:
                warning("Could not find both checkpoints — skipping comparison")
                warning(f"Vanilla: {vanilla_ckpt}")
                warning(f"Distilled: {distilled_ckpt}")
                return
            
            status(f"Vanilla checkpoint:   {vanilla_ckpt.name}")
            status(f"Distilled checkpoint: {distilled_ckpt.name}")
            
            # Load results from training logs
            vanilla_results = self._parse_training_log(self.vanilla_dir / "training.log")
            distilled_results = self._parse_training_log(self.distilled_dir / "training.log")
            
            # Build comparison report
            self._generate_comparison_report(vanilla_results, distilled_results)
            
        except Exception as e:
            warning(f"Comparison failed: {e}")
            traceback.print_exc()
            # Still try to generate report from logs
            vanilla_results = self._parse_training_log(self.vanilla_dir / "training.log")
            distilled_results = self._parse_training_log(self.distilled_dir / "training.log")
            if vanilla_results or distilled_results:
                self._generate_comparison_report(vanilla_results, distilled_results)
    
    def _find_best_checkpoint(self, directory):
        """Find the best checkpoint in a directory."""
        for pattern in ["*best*.pth", "*best*.pt", "*.pth", "*.pt"]:
            matches = list(directory.glob(pattern))
            if matches:
                return matches[0]
        return None
    
    def _parse_training_log(self, log_path):
        """Parse training log to extract final metrics."""
        results = {
            "best_acc": 0.0,
            "final_loss": 0.0,
            "epochs_completed": 0,
            "skipped_batches": 0,
        }
        
        if not log_path.exists():
            return results
        
        try:
            with open(log_path) as f:
                for line in f:
                    if "best accuracy" in line.lower() or "Best validation" in line:
                        # Extract accuracy value
                        import re
                        match = re.search(r'(\d+\.?\d*)%', line)
                        if match:
                            acc = float(match.group(1))
                            results["best_acc"] = max(results["best_acc"], acc)
                    
                    if "Acc@1:" in line:
                        import re
                        match = re.search(r'Acc@1:\s*(\d+\.?\d*)%', line)
                        if match:
                            results["final_acc"] = float(match.group(1))
                        results["epochs_completed"] += 1
                    
                    if "Skipped" in line:
                        import re
                        match = re.search(r'Skipped\s+(\d+)', line)
                        if match:
                            results["skipped_batches"] += int(match.group(1))
        except:
            pass
        
        return results
    
    def _generate_comparison_report(self, vanilla, distilled):
        """Generate and display the comparison report."""
        print()
        
        # Terminal display
        v_acc = vanilla.get("best_acc", 0)
        d_acc = distilled.get("best_acc", 0)
        improvement = d_acc - v_acc
        
        width = 60
        print(f"  {Colors.BOLD}{Colors.CYAN}{'═' * width}{Colors.RESET}")
        print(f"  {Colors.BOLD}{Colors.CYAN}  RESULTS COMPARISON{Colors.RESET}")
        print(f"  {Colors.BOLD}{Colors.CYAN}{'═' * width}{Colors.RESET}")
        print()
        
        # Accuracy comparison
        print(f"  {Colors.BOLD}  Top-1 Accuracy{Colors.RESET}")
        print(f"  {'─' * 44}")
        
        # Vanilla bar
        v_bar_len = int(v_acc / 100 * 30)
        v_bar = f"{Colors.YELLOW}{'█' * v_bar_len}{'░' * (30 - v_bar_len)}{Colors.RESET}"
        print(f"  Vanilla    {v_bar} {Colors.YELLOW}{v_acc:5.1f}%{Colors.RESET}")
        
        # Distilled bar
        d_bar_len = int(d_acc / 100 * 30)
        d_bar = f"{Colors.GREEN}{'█' * d_bar_len}{'░' * (30 - d_bar_len)}{Colors.RESET}"
        print(f"  Distilled  {d_bar} {Colors.GREEN}{d_acc:5.1f}%{Colors.RESET}")
        
        # Improvement
        imp_color = Colors.GREEN if improvement > 0 else Colors.RED
        print(f"\n  {Colors.BOLD}  Improvement: {imp_color}+{improvement:.1f}%{Colors.RESET}")
        print()
        
        # Detailed table
        info_box({
            "Vanilla Best Acc": f"{v_acc:.2f}%",
            "Distilled Best Acc": f"{d_acc:.2f}%",
            "Improvement": f"+{improvement:.2f}%",
            "Vanilla Epochs": vanilla.get("epochs_completed", "N/A"),
            "Distilled Epochs": distilled.get("epochs_completed", "N/A"),
            "Vanilla Skipped Batches": vanilla.get("skipped_batches", 0),
            "Distilled Skipped Batches": distilled.get("skipped_batches", 0),
            "Vanilla Training Time": elapsed_str(self.timings.get("vanilla", 0)),
            "Distilled Training Time": elapsed_str(self.timings.get("distilled", 0)),
        }, title="Detailed Metrics")
        
        # Save JSON report
        report = {
            "timestamp": self.timestamp,
            "config": str(self.config_path.name),
            "vanilla": vanilla,
            "distilled": distilled,
            "improvement_pct": improvement,
            "timings": {k: f"{v:.1f}s" for k, v in self.timings.items()},
        }
        
        report_path = self.comparison_dir / "comparison_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        success(f"Report saved: {report_path}")
        
        # Save markdown report
        md_path = self.comparison_dir / "comparison_report.md"
        with open(md_path, "w") as f:
            f.write(f"# SNN Knowledge Distillation — Experiment Report\n\n")
            f.write(f"**Date:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write(f"**Config:** `{self.config_path.name}`\n\n")
            f.write(f"## Results\n\n")
            f.write(f"| Metric | Vanilla SNN | Distilled SNN | Improvement |\n")
            f.write(f"|--------|-------------|---------------|-------------|\n")
            f.write(f"| Top-1 Accuracy | {v_acc:.2f}% | {d_acc:.2f}% | **+{improvement:.2f}%** |\n")
            f.write(f"| Epochs Completed | {vanilla.get('epochs_completed', 'N/A')} | {distilled.get('epochs_completed', 'N/A')} | - |\n")
            f.write(f"| Skipped Batches | {vanilla.get('skipped_batches', 0)} | {distilled.get('skipped_batches', 0)} | - |\n")
            f.write(f"| Training Time | {elapsed_str(self.timings.get('vanilla', 0))} | {elapsed_str(self.timings.get('distilled', 0))} | - |\n\n")
            f.write(f"## Configuration\n\n")
            f.write(f"- Batch Size: {self.config['training']['batch_size']} (effective: {self.config['training']['batch_size'] * self.config['training']['gradient_accumulation_steps']})\n")
            f.write(f"- Crop Size: {self.config['preprocessing']['crop_size']}×{self.config['preprocessing']['crop_size']}\n")
            f.write(f"- Epochs: {self.config['training']['num_epochs']}\n")
            f.write(f"- LR: {self.config['training']['optimizer']['lr']}\n")
            f.write(f"- Temperature: {self.config['distillation']['temperature']}\n")
        
        success(f"Markdown report saved: {md_path}")
    
    def run(self):
        """Execute the full pipeline."""
        banner()
        
        total_start = time.time()
        
        # Step 0: Hardware detection
        self.detect_hardware()
        
        # Step 1: Validate data
        self.validate_data()
        
        # Step 2: Train vanilla SNN
        vanilla_ok = self.run_training("vanilla")
        if not vanilla_ok:
            error("Vanilla training failed — check logs")
            warning("Continuing to distillation training anyway...")
        
        # Step 3: Train distilled SNN
        distilled_ok = self.run_training("distilled")
        if not distilled_ok:
            error("Distillation training failed — check logs")
        
        # Step 4: Compare results
        self.run_comparison()
        
        # Final summary
        total_time = time.time() - total_start
        
        print(f"\n{Colors.CYAN}{'━' * 60}{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.GREEN}  ✔  Pipeline Complete!{Colors.RESET}")
        print(f"{Colors.CYAN}{'━' * 60}{Colors.RESET}")
        
        info_box({
            "Total Time": elapsed_str(total_time),
            "Results": str(self.results_dir),
            "Comparison": str(self.comparison_dir / "comparison_report.md"),
        }, title="Summary")
        
        print(f"  {Colors.DIM}All results saved to: {self.results_dir}{Colors.RESET}\n")


# ═══════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Enable ANSI colors on Windows
    if sys.platform == "win32":
        os.system("color")
    
    try:
        pipeline = Pipeline()
        pipeline.run()
    except KeyboardInterrupt:
        print(f"\n\n  {Colors.YELLOW}⚠  Pipeline interrupted by user{Colors.RESET}\n")
        sys.exit(1)
    except Exception as e:
        print(f"\n  {Colors.RED}✖  Fatal error: {e}{Colors.RESET}")
        traceback.print_exc()
        sys.exit(1)
