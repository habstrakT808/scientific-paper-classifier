#!/usr/bin/env python3
"""
Simple Windows-compatible Training Monitor for Scientific Paper Classification System
This script monitors the training progress without Unicode characters.
"""

import os
import time
import psutil
import subprocess
import datetime
from pathlib import Path

class SimpleTrainingMonitor:
    def __init__(self):
        self.process_id = None
        self.start_time = None
        self.models_dir = Path("models")
        self.expected_files = [
            "model_randomforest.pkl",
            "model_svm.pkl",
            "model_logisticregression.pkl",
            "model_multinomialnb.pkl",
            "model_gradientboosting.pkl"
        ]

    def find_training_process(self):
        """Find the Python training process"""
        try:
            for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                if 'python' in proc.info['name'].lower() and 'models.py' in ' '.join(proc.cmdline() or []):
                    self.process_id = proc.pid
                    self.start_time = proc.create_time()
                    return True
            return False
        except Exception as e:
            print(f"Error finding process: {e}")
            return False

    def check_process_status(self):
        """Check if training process is still running"""
        if not self.process_id:
            return False
        try:
            proc = psutil.Process(self.process_id)
            return proc.is_running()
        except psutil.NoSuchProcess:
            return False
        except Exception as e:
            print(f"Error checking process: {e}")
            return False

    def get_model_status(self):
        """Get information about model files"""
        completed = []
        for file_name in self.expected_files:
            file_path = self.models_dir / file_name
            if file_path.exists():
                stat = file_path.stat()
                size_mb = stat.st_size / (1024 * 1024)
                mod_time = datetime.datetime.fromtimestamp(stat.st_mtime)
                completed.append({
                    'name': file_name,
                    'size_mb': size_mb,
                    'modified': mod_time
                })
        return completed

    def get_process_info(self):
        """Get information about the training process"""
        if not self.process_id:
            return None
        try:
            proc = psutil.Process(self.process_id)
            return {
                'pid': proc.pid,
                'status': 'running' if proc.is_running() else 'stopped',
                'cpu_percent': proc.cpu_percent(),
                'memory_mb': proc.memory_info().rss / (1024 * 1024),
                'create_time': datetime.datetime.fromtimestamp(proc.create_time)
            }
        except:
            return {
                'pid': self.process_id,
                'status': 'stopped',
                'cpu_percent': 0,
                'memory_mb': 0,
                'create_time': None
            }

    def display_status(self):
        """Display current training status"""
        os.system('cls' if os.name == 'nt' else 'clear')

        print("=" * 70)
        print("SCIENTIFIC PAPER CLASSIFICATION - TRAINING MONITOR")
        print("=" * 70)
        print(f"Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()

        # Process information
        proc_info = self.get_process_info()
        if proc_info:
            print(f"Process Status: {proc_info['status'].upper()}")
            print(f"Process ID: {proc_info['pid']}")
            print(f"CPU Usage: {proc_info['cpu_percent']:.1f}%")
            print(f"Memory Usage: {proc_info['memory_mb']:.1f} MB")
            if proc_info['create_time']:
                duration = datetime.datetime.now() - proc_info['create_time']
                print(f"Running Time: {self.format_duration(duration.total_seconds())}")
        else:
            print("No training process found")
            print("Looking for: python src/models.py")
        print()

        # Model files status
        print("Model Files Status:")
        print("-" * 50)

        completed_models = self.get_model_status()
        completed_count = len(completed_models)

        if completed_models:
            for model in completed_models:
                size_str = f"{model['size_mb']:.1f} MB" if model['size_mb'] < 1024 else f"{model['size_mb']/1024:.1f} GB"
                time_str = model['modified'].strftime("%H:%M:%S")
                print(f"[DONE] {model['name']:<30} {size_str:>10} {time_str}")

        # Show pending models
        for file_name in self.expected_files:
            if not any(m['name'] == file_name for m in completed_models):
                print(f"[WAIT] {file_name:<30} {'--':>10} {'--':>10}")

        print("-" * 50)
        print(f"Progress: {completed_count}/{len(self.expected_files)} models completed")

        if completed_count > 0:
            total_size = sum(m['size_mb'] for m in completed_models)
            total_str = f"{total_size:.1f} MB" if total_size < 1024 else f"{total_size/1024:.1f} GB"
            print(f"Total Size: {total_str}")

        print()

        # ETA estimation
        if proc_info and proc_info['status'] == 'running' and completed_count > 0:
            avg_time_per_model = (datetime.datetime.now() - proc_info['create_time']).total_seconds() / completed_count
            remaining = len(self.expected_files) - completed_count
            eta_seconds = avg_time_per_model * remaining
            eta_time = datetime.datetime.now() + datetime.timedelta(seconds=eta_seconds)
            print(f"Estimated Completion: {eta_time.strftime('%H:%M:%S')}")
            print(f"Remaining Time: {self.format_duration(eta_seconds)}")
        elif proc_info and proc_info['status'] == 'running':
            print("Estimating time... (waiting for first model)")

        print()
        print("Commands:")
        print("  Ctrl+C: Stop monitoring")
        print()

    def format_duration(self, seconds):
        """Format duration nicely"""
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            minutes = seconds // 60
            secs = seconds % 60
            return f"{minutes}m {secs}s"
        else:
            hours = seconds // 3600
            minutes = (seconds % 3600) // 60
            return f"{hours}h {minutes}m"

    def monitor_training(self):
        """Main monitoring loop"""
        print("Starting training monitor...")
        print("Looking for training process...")

        if not self.find_training_process():
            print("No training process found!")
            print("Make sure training is running with: python src/models.py")
            return

        print(f"Found training process (PID: {self.process_id})")
        print("Starting real-time monitoring...")
        print("Press Ctrl+C to stop monitoring\n")

        try:
            while True:
                self.display_status()

                # Check if training is complete
                completed_models = self.get_model_status()
                completed_count = len(completed_models)

                if completed_count == len(self.expected_files):
                    print("\n" + "=" * 70)
                    print("TRAINING COMPLETED SUCCESSFULLY!")
                    print("=" * 70)
                    print(f"All {len(self.expected_files)} models trained successfully")
                    break

                # Check if process died
                if not self.check_process_status():
                    print("\nWarning: Training process stopped unexpectedly!")
                    print(f"Completed: {completed_count}/{len(self.expected_files)} models")
                    break

                # Wait before next update
                time.sleep(3)

        except KeyboardInterrupt:
            print("\n\nMonitoring stopped by user")

def main():
    """Main function"""
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        # Quick status mode
        monitor = SimpleTrainingMonitor()
        if monitor.find_training_process():
            proc_info = monitor.get_process_info()
            completed_models = monitor.get_model_status()
            print(f"Status: {proc_info['status']} | "
                  f"Completed: {len(completed_models)}/{len(monitor.expected_files)} models | "
                  f"CPU: {proc_info['cpu_percent']:.1f}% | "
                  f"Memory: {proc_info['memory_mb']:.1f}MB")
        else:
            print("No training process found")
    else:
        # Full monitoring mode
        monitor = SimpleTrainingMonitor()
        monitor.monitor_training()

if __name__ == "__main__":
    main()