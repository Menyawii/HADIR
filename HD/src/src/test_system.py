import os
import sys

# Add project to path
sys.path.append(os.path.dirname(os.path.abspath(r"c:/Users/ymeny/Desktop/HADER/HD")))

from core.evaluation.accuracy_evaluator import AccuracyEvaluator
from core.utils.config import Config

def main():
    print("🎯 Face Recognition System - Simple Evaluation")
    print("=" * 50)
    
    evaluator = AccuracyEvaluator("test_dataset/")
    
    # Load test data
    test_data = evaluator.prepare_test_dataset()
    
    if len(test_data) == 0:
        print("❌ No test data found!")
        print("\n📋 Create this structure:")
        print("test_dataset/")
        print("├── person1/")
        print("│   ├── photo1.jpg")
        print("│   └── photo2.jpg")
        print("├── person2/")
        print("│   ├── photo1.jpg")
        print("│   └── photo2.jpg")
        return
    
    print(f"✅ Testing with {len(test_data)} people")
    
    # Run threshold testing
    results = evaluator.test_multiple_thresholds(test_data)
    
    # Generate report
    evaluator.generate_simple_report(results)
    
    print(f"\n🎯 Results:")
    print(f"   Current threshold: {results['current_threshold']}")
    print(f"   Best threshold: {results['best_threshold']}")
    print(f"   Best accuracy: {results['best_accuracy']:.3f}")
    
    if results['best_threshold'] != results['current_threshold']:
        print(f"\n💡 RECOMMENDATION: Update Config.py")
        print(f"   Change FACE_RECOGNITION_THRESHOLD to {results['best_threshold']}")

if __name__ == "__main__":
    main()
