"""
Complete training pipeline - Run all steps
"""
import os
import sys
import time
from pathlib import Path
import subprocess

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.utils.logger import setup_logger

def run_script(script_name, description):
    """Run a Python script and handle errors"""
    logger.info(f"\n{'='*60}")
    logger.info(f"{description}")
    logger.info(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False
        )
        
        elapsed_time = time.time() - start_time
        logger.info(f"\n✓ {description} completed successfully!")
        logger.info(f"  Time taken: {elapsed_time/60:.2f} minutes")
        
        return True
        
    except subprocess.CalledProcessError as e:
        logger.error(f"\n✗ {description} failed!")
        logger.error(f"  Error: {e}")
        return False

def main():
    # Setup logger
    logger = setup_logger(__name__, log_file='outputs/logs/pipeline.log')
    
    logger.info("\n" + "="*60)
    logger.info("ACCENT IDENTIFIER - COMPLETE TRAINING PIPELINE")
    logger.info("="*60)
    logger.info(f"Started at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    pipeline_start = time.time()
    
    # Define pipeline steps
    steps = [
        ('scripts/01_preprocess_data.py', 'STEP 1: Data Preprocessing'),
        ('scripts/02_extract_features.py', 'STEP 2: Feature Extraction'),
        ('scripts/03_train_model.py', 'STEP 3: Model Training'),
        ('scripts/04_evaluate_model.py', 'STEP 4: Model Evaluation'),
    ]
    
    # Run each step
    for script, description in steps:
        success = run_script(script, description)
        
        if not success:
            logger.error("\nPipeline failed! Please check the logs.")
            sys.exit(1)
    
    # Pipeline complete
    total_time = time.time() - pipeline_start
    
    logger.info("\n" + "="*60)
    logger.info("🎉 PIPELINE COMPLETED SUCCESSFULLY! 🎉")
    logger.info("="*60)
    logger.info(f"Total time: {total_time/60:.2f} minutes ({total_time/3600:.2f} hours)")
    logger.info(f"Finished at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    logger.info("\n📊 Next Steps:")
    logger.info("  1. Check outputs/figures/ for visualizations")
    logger.info("  2. Review outputs/logs/ for detailed logs")
    logger.info("  3. Run the web app: streamlit run webapp/app.py")
    logger.info("  4. Test with new audio files!")
    
    logger.info("\n" + "="*60)

if __name__ == "__main__":
    # Setup logger at module level
    logger = setup_logger(__name__)
    main()