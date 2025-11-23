#!/usr/bin/env python3
"""
Real-time Training Monitor for Scientific Paper Classification System
This script monitors the training progress and provides real-time updates.
"""

import os
import time
import psutil
import subprocess
import datetime
from pathlib import Path

class TrainingMonitor:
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
        self.completed_models = []

    def find_training_process(self):
        """Find the Python training process"""
        try:
            # Look for python processes running models.py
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

    def get_file_info(self):
        """Get information about model files"""
        file_info = []
        for file_name in self.expected_files:
            file_path = self.models_dir / file_name
            if file_path.exists():
                stat = file_path.stat()
                size_mb = stat.st_size / (1024 * 1024)
                mod_time = datetime.datetime.fromtimestamp(stat.st_mtime)
                file_info.append({
                    'name': file_name,
                    'size_mb': size_mb,
                    'modified': mod_time,
                    'exists': True
                })
            else:
                file_info.append({
                    'name': file_name,
                    'size_mb': 0,
                    'modified': None,
                    'exists': False
                })
        return file_info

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
                'create_time': datetime.datetime.fromtimestamp(proc.create_time),
                'cmdline': ' '.join(proc.cmdline() or [])
            }
        except:
            return {
                'pid': self.process_id,
                'status': 'stopped',
                'cpu_percent': 0,
                'memory_mb': 0,
                'create_time': None,
                'cmdline': 'Unknown'
            }

    def format_file_size(self, size_mb):
        """Format file size nicely"""
        if size_mb < 1:
            return f"{size_mb * 1024:.1f} KB"
        elif size_mb < 1024:
            return f"{size_mb:.1f} MB"
        else:
            return f"{size_mb / 1024:.1f} GB"

    def format_time(self, dt):
        """Format datetime nicely"""
        return dt.strftime("%H:%M:%S")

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

    def display_status(self):
        """Display current training status"""
        os.system('cls' if os.name == 'nt' else 'clear')

        print("=" * 80)
        print("🤖 SCIENTIFIC PAPER CLASSIFICATION - TRAINING MONITOR")
        print("=" * 80)
        print(f"📅 Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()

        # Process information
        proc_info = self.get_process_info()
        if proc_info:
            print(f"🔄 Process Status: {proc_info['status'].upper()}")
            print(f"🆔 Process ID: {proc_info['pid']}")
            print(f"💻 CPU Usage: {proc_info['cpu_percent']:.1f}%")
            print(f"🧠 Memory Usage: {proc_info['memory_mb']:.1f} MB")
            if proc_info['create_time']:
                duration = datetime.datetime.now() - proc_info['create_time']
                print(f"⏱️  Running Time: {self.format_duration(duration.total_seconds())}")
            print(f"📝 Command: {proc_info['cmdline']}")
        else:
            print("❌ No training process found")
            print("   Looking for: python src/models.py")
        print()

        # File information
        print("📁 Model Files Status:")
        print("-" * 50)

        file_info = self.get_file_info()
        completed_count = 0
        total_size = 0

        for info in file_info:
            status = "✅" if info['exists'] else "⏳️"
            size_str = self.format_file_size(info['size_mb'])

            if info['exists']:
                completed_count += 1
                total_size += info['size_mb']
                mod_time_str = self.format_time(info['modified'])
            else:
                mod_time_str = "N/A"

            print(f"{status} {info['name']:<30} {size_str:>8} {mod_time_str}")

        print("-" * 50)
        print(f"📊 Progress: {completed_count}/{len(self.expected_files)} models completed")
        if total_size > 0:
            print(f"💾 Total Size: {self.format_file_size(total_size)}")

        print()

        # ETA estimation
        if proc_info and proc_info['status'] == 'running':
            if completed_count == 0:
                print("⏳️ Estimating time... (waiting for first model)")
            else:
                avg_time_per_model = (datetime.datetime.now() - proc_info['create_time']).total_seconds() / max(completed_count, 1)
                remaining = len(self.expected_files) - completed_count
                eta_seconds = avg_time_per_model * remaining
                eta_time = datetime.datetime.now() + datetime.timedelta(seconds=eta_seconds)
                print(f"⏱️  Estimated Completion: {self.format_time(eta_time)}")
                print(f"⏳️  Remaining Time: {self.format_duration(eta_seconds)}")

        print()
        print("💡 Commands:")
        print("   Ctrl+C: Stop monitoring")
        print("   'q': Quick quit")
        print()

    def monitor_training(self):
        """Main monitoring loop"""
        print("Starting training monitor...")
        print("Looking for training process...")

        if not self.find_training_process():
            print("❌ No training process found!")
            print("   Make sure training is running with: python src/models.py")
            return

        print(f"✅ Found training process (PID: {self.process_id})")
        print("Starting real-time monitoring...")
        print("Press Ctrl+C to stop monitoring\n")

        try:
            while True:
                self.display_status()

                # Check if training is complete
                file_info = self.get_file_info()
                completed_count = sum(1 for info in file_info if info['exists'])

                if completed_count == len(self.expected_files):
                    print("\n" + "=" * 80)
                    print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
                    print("=" * 80)
                    print(f"✅ All {len(self.expected_files)} models trained successfully")

                    total_size = sum(info['size_mb'] for info in file_info)
                    print(f"💾 Total model size: {self.format_file_size(total_size)}")
                    break

                # Check if process died
                if not self.check_process_status():
                    print("\n⚠️  Warning: Training process stopped unexpectedly!")
                    print(f"   Completed: {completed_count}/{len(self.expected_files)} models")
                    break

                # Wait before next update
                time.sleep(3)

        except KeyboardInterrupt:
            print("\n\n👋 Monitoring stopped by user")

    def quick_status(self):
        """Quick status check"""
        if not self.find_training_process():
            print("❌ No training process found")
            return

        proc_info = self.get_process_info()
        file_info = self.get_file_info()
        completed_count = sum(1 for info in file_info if info['exists'])

        print(f"Status: {proc_info['status']} | "
              f"Completed: {completed_count}/{len(self.expected_files)} models | "
              f"CPU: {proc_info['cpu_percent']:.1f}% | "
              f"Memory: {proc_info['memory_mb']:.1f}MB")

def main():
    """Main function"""
    import sys

    # Check command line arguments
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        # Quick status mode
        monitor = TrainingMonitor()
        monitor.quick_status()
    else:
        # Full monitoring mode
        monitor = TrainingMonitor()
        monitor.monitor_training()

if __name__ == "__main__":
    main()